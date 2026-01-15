# =============================================================================
# ReFT Laplace Evaluation (支持多模型、多数据集)
# 使用: python laplace.py --model llama2-7b --dataset arc-c
# =============================================================================

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    DataCollatorWithPadding,
)

# 添加父目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyreft
from pyreft.dataset import get_intervention_locations
from accelerate import Accelerator
from laplace import Laplace
from laplace.baselaplace import ParametricLaplace
from torch.nn.utils import vector_to_parameters

# Local imports
from experiment_config import get_model_config, get_dataset_config, MODELS, DATASETS
from data_utils import load_tokenizer, get_label_tokens, get_dataset_and_preprocess, register_pyvene_model_mapping

# =============================================================================
# MONKEY PATCHES (从 reft_laplace.py 移植)
# =============================================================================

# [PATCH 1] Fix PyReFT broken __str__
import pyvene.models.intervenable_base
def safe_str(self):
    return f"<{self.__class__.__name__} (Patched)>"
pyvene.models.intervenable_base.BaseModel.__str__ = safe_str

# [PATCH 2] Fix ASDL crash on ReFT containers
from asdl.operations.operation import OperationContext
_original_batch_grads = OperationContext.batch_grads

def _safe_batch_grads(self, module, flatten=False):
    if not isinstance(module, (nn.Linear, nn.Conv2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.Embedding)):
        return None
    try:
        return _original_batch_grads(self, module, flatten=flatten)
    except Exception:
        return None
OperationContext.batch_grads = _safe_batch_grads

# [PATCH 3] Fix ASDL Batch Gradient Shape Mismatch for ReFT
import laplace.curvature.asdl as asdl_module
from asdl.core import extend
from asdl.operations import OP_BATCH_GRADS

def patched_batch_gradient(model, closure, input_shape, return_outputs=False):
    with extend(model, OP_BATCH_GRADS) as cxt:
        outputs = closure()
        grads = []
        N = input_shape[0]
        
        for module in model.modules():
            g = cxt.batch_grads(module, flatten=True)
            if g is not None:
                if len(input_shape) == 2:
                    if g.shape[0] > N:
                        effective_len = g.shape[0] // N
                        grads.append(g.reshape(N, effective_len, -1).sum(1))
                    else:
                        grads.append(g)
                else:
                    if g.shape[0] > N:
                         grads.append(g.reshape(N, -1, g.shape[-1]).sum(1))
                    else:
                        grads.append(g)
                        
        if not grads:
             return None, outputs if return_outputs else None
             
        grads = torch.cat(grads, dim=-1)
        
    if return_outputs:
        return grads, outputs
    else:
        return grads

asdl_module.batch_gradient = patched_batch_gradient

# [PATCH 4] Fix BFloat16/Float32 dtype mismatch
from laplace.utils.matrix import KronDecomposed

if not hasattr(KronDecomposed, '_inv_square_form_patched'):
    _original_inv_square_form = KronDecomposed.inv_square_form

    def patched_inv_square_form(self, W):
        target_dtype = None
        if hasattr(self, 'eigenvectors') and self.eigenvectors:
            try:
                first_eigvec = self.eigenvectors[0][0]
                target_dtype = first_eigvec.dtype
            except (IndexError, AttributeError, TypeError):
                pass
        
        if target_dtype is not None:
            W = W.to(target_dtype)
        
        SW = self._bmm(W, exponent=-1)
        return torch.bmm(W, SW.transpose(1, 2))

    KronDecomposed.inv_square_form = patched_inv_square_form
    KronDecomposed._inv_square_form_patched = True


# =============================================================================
# CLI Arguments
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="ReFT Laplace Evaluation")
    
    parser.add_argument("--model", type=str, default="llama2-7b", choices=list(MODELS.keys()))
    parser.add_argument("--dataset", type=str, default="arc-c", choices=list(DATASETS.keys()))
    
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--checkpoint_step", type=str, default="final")
    parser.add_argument("--output_dir", type=str, default=None)
    
    parser.add_argument("--max_length", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--intervention_positions", type=str, default="f3+l2")
    parser.add_argument("--n_samples", type=int, default=50)
    
    args = parser.parse_args()
    
    if args.checkpoint_dir is None:
        args.checkpoint_dir = f"./outputs/{args.model}_{args.dataset}"
    if args.output_dir is None:
        args.output_dir = f"./outputs_laplace/{args.model}_{args.dataset}"
    
    return args


# =============================================================================
# Helper Functions
# =============================================================================
def calculate_metrics(preds, confs, labels, n_bins=15):
    p = np.array(preds); c = np.array(confs); l = np.array(labels)
    acc = float(np.mean(p == l))
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (c > bin_boundaries[i]) & (c <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            bin_acc = np.mean(p[mask] == l[mask])
            bin_conf = np.mean(c[mask])
            ece += np.abs(bin_acc - bin_conf) * (mask.sum() / len(l))
    
    return acc, float(ece), float(np.mean(c))


class WrappedReftModel(nn.Module):
    """Laplace-safe wrapper for ReFT model"""
    def __init__(self, reft_model, intervention_params, label_ids):
        super().__init__()
        object.__setattr__(self, '_reft_model', reft_model)
        
        self.first_n = int(intervention_params.split('+')[0][1:])
        self.last_n = int(intervention_params.split('+')[1][1:])
        self.id_list = label_ids
        self.num_interventions = len(reft_model.interventions)
        
        # Register trainable layers for Laplace
        self.trainable_layers = nn.ModuleDict()
        for name, module in reft_model.named_modules():
            if not name:
                continue
            has_trainable = any(p.requires_grad for p in module.parameters(recurse=False))
            if has_trainable:
                safe_name = name.replace('.', '_').replace('#', '_')
                self.trainable_layers[safe_name] = module

    def to(self, device):
        self._reft_model.to(device)
        return super().to(device)
    
    @property
    def reft_model(self):
        return self._reft_model

    def forward(self, input_ids, attention_mask=None, **kwargs):
        kwargs.pop('labels', None)
        bs = input_ids.shape[0]
        real_lens = attention_mask.sum(dim=1).int()
        seq_len = input_ids.shape[1]
        
        samples_locs = []
        for i in range(bs):
            pad_len = seq_len - real_lens[i].item()
            locs = get_intervention_locations(
                last_position=real_lens[i].item(),
                first_n=self.first_n,
                last_n=self.last_n,
                pad_mode="last",
                num_interventions=1,
                share_weights=True
            )[0]
            samples_locs.append([l + pad_len for l in locs])

        target_unit_locations = [samples_locs] * self.num_interventions

        outputs = self._reft_model(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            unit_locations={"sources->base": (None, target_unit_locations)}
        )
        
        if isinstance(outputs, tuple):
            intervened_output = outputs[1]
        else:
            intervened_output = outputs
        logits = intervened_output.logits if hasattr(intervened_output, "logits") else intervened_output
        
        return logits[:, -1, self.id_list]


class LaplaceSafeView(nn.Module):
    """Wrapper that only exposes nn.Linear layers for Laplace"""
    def __init__(self, wrapped_model):
        super().__init__()
        object.__setattr__(self, '_wrapped_model', wrapped_model)
        self.linear_layers = nn.ModuleDict()
        
        for name, module in wrapped_model.reft_model.named_modules():
            if isinstance(module, nn.Linear) and any(p.requires_grad for p in module.parameters()):
                safe_name = name.replace('.', '_').replace('#', '_')
                self.linear_layers[safe_name] = module
        
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  [Laplace] {len(self.linear_layers)} nn.Linear layers, {n_params:,} params")

    def to(self, device):
        self._wrapped_model.to(device)
        return super().to(device)
    
    def forward(self, *args, **kwargs):
        return self._wrapped_model(*args, **kwargs)


def eval_laplace(model, train_loader, eval_loader, device, n_samples=50):
    """Run Laplace K-FAC evaluation"""
    laplace_model = LaplaceSafeView(model)
    
    # Device-aware DataLoader
    class DeviceDataLoader:
        def __init__(self, dl, dev):
            self.dataloader = dl
            self.device = dev
            self.dataset = dl.dataset
        def __iter__(self):
            for batch in self.dataloader:
                yield {k: v.to(self.device) for k, v in batch.items()}
        def __len__(self):
            return len(self.dataloader)
    
    train_loader_gpu = DeviceDataLoader(train_loader, device)
    
    # Fit Laplace
    print("  [Laplace] Fitting K-FAC...")
    la = Laplace(laplace_model, 'classification',
                 subset_of_weights='all',
                 hessian_structure='kron')
    
    la.fit(train_loader_gpu)
    
    # Optimize prior
    print("  [Laplace] Optimizing prior precision...")
    la.optimize_prior_precision(method='val_gd', 
                                val_loader=eval_loader, 
                                n_steps=100, 
                                lr=1e-1)
    print(f"  Prior Precision: {la.prior_precision}")
    
    # Bayesian evaluation
    print("  [Laplace] Bayesian evaluation...")
    from laplace.utils.utils import normal_samples
    
    preds, labels_list, confs = [], [], []
    total_nll = 0.0
    total_samples = 0
    
    for batch in tqdm(eval_loader, desc="Laplace Eval"):
        batch_labels = batch.pop('labels')
        batch = {k: v.to(device) for k, v in batch.items()}
        
        with torch.enable_grad():
            f_mu, f_var = la._glm_predictive_distribution(batch)
        
        f_samples = normal_samples(f_mu.detach(), f_var.detach(), n_samples)
        probs = torch.softmax(f_samples, dim=-1).mean(dim=0)
        
        # NLL
        log_probs = torch.log(probs.clamp(min=1e-10))
        nll = torch.nn.functional.nll_loss(log_probs, batch_labels.to(device), reduction='sum')
        total_nll += nll.item()
        total_samples += batch_labels.shape[0]
        
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        
        preds.extend(p.float().cpu().numpy())
        labels_list.extend(batch_labels.float().cpu().numpy())
        confs.extend(c.float().cpu().numpy())

    acc, ece, avg_conf = calculate_metrics(preds, confs, labels_list)
    avg_nll = total_nll / total_samples
    
    del la
    torch.cuda.empty_cache()
    
    return {"acc": acc, "ece": ece, "nll": avg_nll, "conf": avg_conf}


def eval_map(model, dataloader, device):
    """Standard MAP evaluation"""
    model.eval()
    preds, labels, confs = [], [], []
    total_nll = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="MAP Eval"):
            batch_labels = batch.pop('labels')
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            probs = torch.softmax(logits, dim=-1)
            
            log_probs = torch.log(probs.clamp(min=1e-10))
            nll = torch.nn.functional.nll_loss(log_probs, batch_labels.to(device), reduction='sum')
            total_nll += nll.item()
            total_samples += batch_labels.shape[0]
            
            preds.extend(probs.argmax(dim=-1).float().cpu().numpy())
            labels.extend(batch_labels.float().cpu().numpy())
            confs.extend(probs.max(dim=-1).values.float().cpu().numpy())

    acc, ece, avg_conf = calculate_metrics(preds, confs, labels)
    return {"acc": acc, "ece": ece, "nll": total_nll/total_samples, "conf": avg_conf}


# =============================================================================
# Main
# =============================================================================
def main():
    args = parse_args()
    
    model_cfg = get_model_config(args.model)
    dataset_cfg = get_dataset_config(args.dataset)
    
    print("=" * 60)
    print(f"ReFT Laplace Evaluation")
    print(f"  Model: {args.model} -> {model_cfg['name']}")
    print(f"  Dataset: {args.dataset} -> {dataset_cfg['path']}")
    print(f"  Checkpoint: {args.checkpoint_dir}/{args.checkpoint_step}")
    print("=" * 60)
    
    accelerator = Accelerator(mixed_precision="bf16")
    device = accelerator.device
    
    # 1. Load Data
    print("\n[1] Loading Data...")
    tokenizer = load_tokenizer(model_cfg['name'])
    
    train_data, eval_data, preprocess_fn, num_choices = get_dataset_and_preprocess(
        args.dataset, tokenizer, args.max_length
    )
    
    with accelerator.main_process_first():
        train_tokenized = train_data.map(preprocess_fn, batched=True, remove_columns=train_data.column_names)
        eval_tokenized = eval_data.map(preprocess_fn, batched=True, remove_columns=eval_data.column_names)
    
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_dl = DataLoader(train_tokenized, shuffle=False, collate_fn=collator, batch_size=args.batch_size)
    eval_dl = DataLoader(eval_tokenized, collate_fn=collator, batch_size=args.batch_size)
    
    label_ids = get_label_tokens(tokenizer, dataset_cfg['type'], num_choices)
    print(f"  Train: {len(train_data)}, Eval: {len(eval_data)}, Label IDs: {label_ids}")

    # 2. Load Model
    print("\n[2] Loading Model...")
    register_pyvene_model_mapping(model_cfg['name'])
    
    ckpt_path = f"{args.checkpoint_dir}/{args.checkpoint_step}"
    dtype_str = model_cfg.get('dtype', 'bfloat16')
    model_dtype = torch.bfloat16 if dtype_str == 'bfloat16' else torch.float16
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg['name'], torch_dtype=model_dtype, use_cache=False
    )
    reft_model = pyreft.ReftModel.load(ckpt_path, base_model)
    model = WrappedReftModel(reft_model, args.intervention_positions, label_ids)
    model.to(device)

    # 3. Evaluations
    results = {}
    
    print("\n" + "="*60)
    print("[1] MAP Evaluation")
    print("="*60)
    results['MAP'] = eval_map(model, eval_dl, device)
    print(f"  ACC: {results['MAP']['acc']:.4f}  ECE: {results['MAP']['ece']:.4f}  NLL: {results['MAP']['nll']:.4f}")
    
    print("\n" + "="*60)
    print("[2] Laplace (K-FAC) Evaluation")
    print("="*60)
    results['Laplace'] = eval_laplace(model, train_dl, eval_dl, device, n_samples=args.n_samples)
    print(f"  ACC: {results['Laplace']['acc']:.4f}  ECE: {results['Laplace']['ece']:.4f}  NLL: {results['Laplace']['nll']:.4f}")
    
    # 4. Summary
    print("\n" + "="*60)
    print(f"SUMMARY: {args.model} on {args.dataset}")
    print("="*60)
    print(f"{'Method':<12} {'ACC':>8} {'ECE':>8} {'NLL':>8} {'Conf':>8}")
    print("-" * 48)
    for method, res in results.items():
        print(f"{method:<12} {res['acc']:>8.4f} {res['ece']:>8.4f} {res['nll']:>8.4f} {res['conf']:>8.4f}")
    print("="*60)
    
    # 5. Save
    os.makedirs(args.output_dir, exist_ok=True)
    with open(f"{args.output_dir}/laplace_results.json", "w") as f:
        json.dump({"model": args.model, "dataset": args.dataset, "results": results}, f, indent=2)
    print(f"\nResults saved to {args.output_dir}/laplace_results.json")


if __name__ == "__main__":
    main()
