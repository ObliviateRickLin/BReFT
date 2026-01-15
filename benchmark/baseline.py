# =============================================================================
# ReFT Baseline Evaluation (支持多模型、多数据集)
# 使用: python baseline.py --model llama2-7b --dataset arc-c
# =============================================================================

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    DataCollatorWithPadding,
)

# 添加父目录到 path 以导入 pyreft
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyreft
from pyreft.dataset import get_intervention_locations
from accelerate import Accelerator

# Local imports
from experiment_config import get_model_config, get_dataset_config, MODELS, DATASETS
from data_utils import load_tokenizer, get_label_tokens, get_dataset_and_preprocess, register_pyvene_model_mapping

# =============================================================================
# Patches
# =============================================================================
import pyvene.models.intervenable_base
def safe_str(self):
    return f"<{self.__class__.__name__} (Patched)>"
pyvene.models.intervenable_base.BaseModel.__str__ = safe_str


# =============================================================================
# CLI Arguments
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="ReFT Baseline Evaluation")
    
    # Model & Dataset
    parser.add_argument("--model", type=str, default="llama2-7b",
                        choices=list(MODELS.keys()),
                        help="Model key from experiment_config.py")
    parser.add_argument("--dataset", type=str, default="arc-c",
                        choices=list(DATASETS.keys()),
                        help="Dataset key from experiment_config.py")
    
    # Paths
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Checkpoint directory. Default: ./outputs/{model}_{dataset}")
    parser.add_argument("--checkpoint_step", type=str, default="final",
                        help="Checkpoint to load for single-model methods")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory. Default: ./outputs_baselines/{model}_{dataset}")
    
    # Evaluation
    parser.add_argument("--max_length", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--intervention_positions", type=str, default="f3+l2")
    
    # MC Dropout
    parser.add_argument("--n_mc_samples", type=int, default=100)
    
    # Ensemble (论文: "most recent 3 checkpoints when available")
    # 在每个评估步骤，使用该步骤之前的最近 3 个 checkpoints
    # 例如：评估 step 10000 时，使用 8000, 9000, 10000
    parser.add_argument("--ensemble_steps", nargs="+", 
                        default=["8000", "9000", "10000"],
                        help="Checkpoint steps for ensemble (use most recent 3)")
    
    args = parser.parse_args()
    
    # Default paths
    if args.checkpoint_dir is None:
        args.checkpoint_dir = f"./outputs/{args.model}_{args.dataset}"
    if args.output_dir is None:
        args.output_dir = f"./outputs_baselines/{args.model}_{args.dataset}"
    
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
    
    avg_conf = float(np.mean(c))
    return acc, float(ece), avg_conf


def compute_nll(probs, labels):
    log_probs = np.log(np.clip(probs, 1e-10, 1.0))
    nll = -np.mean(log_probs[np.arange(len(labels)), labels])
    return float(nll)


# =============================================================================
# Model Wrapper
# =============================================================================
class WrappedReftModel(nn.Module):
    def __init__(self, reft_model, intervention_params, label_ids):
        super().__init__()
        object.__setattr__(self, '_reft_model', reft_model)
        
        self.first_n = int(intervention_params.split('+')[0][1:])
        self.last_n = int(intervention_params.split('+')[1][1:])
        self.id_list = label_ids
        self.num_interventions = len(reft_model.interventions)
    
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


# =============================================================================
# Evaluation Functions
# =============================================================================
def eval_map(model, dataloader, device):
    model.eval()
    all_logits, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="MAP Eval"):
            labels = batch.pop('labels')
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            all_logits.append(logits.float().cpu())
            all_labels.append(labels)
    
    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_probs = F.softmax(all_logits, dim=-1).numpy()
    
    preds = all_probs.argmax(axis=-1)
    confs = all_probs.max(axis=-1)
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, all_labels)
    nll = compute_nll(all_probs, all_labels)
    
    return {"acc": acc, "ece": ece, "nll": nll, "conf": avg_conf}


def eval_mc_dropout(model, dataloader, device, n_samples=100):
    model.eval()
    
    dropout_modules = []
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            dropout_modules.append(m)
            m.train()
    
    print(f"  [MC Dropout] Enabled {len(dropout_modules)} dropout layers")
    
    all_probs_samples = []
    all_labels = None
    
    for sample_idx in tqdm(range(n_samples), desc="MC Sampling"):
        sample_logits, sample_labels = [], []
        
        with torch.no_grad():
            for batch in dataloader:
                labels = batch.pop('labels')
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch)
                sample_logits.append(logits.float().cpu())
                if sample_idx == 0:
                    sample_labels.append(labels)
        
        sample_logits = torch.cat(sample_logits, dim=0)
        all_probs_samples.append(F.softmax(sample_logits, dim=-1).numpy())
        
        if sample_idx == 0:
            all_labels = torch.cat(sample_labels, dim=0).numpy()
    
    for m in dropout_modules:
        m.eval()
    
    all_probs_samples = np.stack(all_probs_samples, axis=0)
    all_probs = all_probs_samples.mean(axis=0)
    
    preds = all_probs.argmax(axis=-1)
    confs = all_probs.max(axis=-1)
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, all_labels)
    nll = compute_nll(all_probs, all_labels)
    
    return {"acc": acc, "ece": ece, "nll": nll, "conf": avg_conf}


def eval_temperature_scaling(model, dataloader, device):
    model.eval()
    all_logits, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Collecting Logits"):
            labels = batch.pop('labels')
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            all_logits.append(logits.float().cpu())
            all_labels.append(labels)
    
    all_logits = torch.cat(all_logits, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    def nll_with_temp(T):
        T = max(T, 0.01)
        scaled_logits = all_logits / T
        probs = np.exp(scaled_logits - scaled_logits.max(axis=-1, keepdims=True))
        probs = probs / probs.sum(axis=-1, keepdims=True)
        log_probs = np.log(np.clip(probs, 1e-10, 1.0))
        nll = -np.mean(log_probs[np.arange(len(all_labels)), all_labels])
        return nll
    
    best_T, best_nll = 1.0, nll_with_temp(1.0)
    for T in np.linspace(0.1, 5.0, 50):
        nll = nll_with_temp(T)
        if nll < best_nll:
            best_nll = nll
            best_T = T
    
    result = minimize_scalar(nll_with_temp, bounds=(0.1, 5.0), method='bounded')
    if result.fun < best_nll:
        best_T = result.x
    
    print(f"  [Temp Scaling] Optimal T = {best_T:.4f}")
    
    scaled_logits = all_logits / best_T
    probs = np.exp(scaled_logits - scaled_logits.max(axis=-1, keepdims=True))
    all_probs = probs / probs.sum(axis=-1, keepdims=True)
    
    preds = all_probs.argmax(axis=-1)
    confs = all_probs.max(axis=-1)
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, all_labels)
    nll = compute_nll(all_probs, all_labels)
    
    return {"acc": acc, "ece": ece, "nll": nll, "conf": avg_conf, "T": best_T}


def eval_checkpoint_ensemble(model_name, model_dtype, tokenizer, label_ids, 
                              dataloader, device, checkpoint_dir, ensemble_steps, 
                              intervention_positions):
    all_probs_list = []
    all_labels = None
    
    for step in ensemble_steps:
        step_str = str(step)
        ckpt_path = f"{checkpoint_dir}/step_{step_str}" if step_str != "final" else f"{checkpoint_dir}/final"
        
        if not os.path.exists(ckpt_path):
            print(f"  [Ensemble] Skipping {ckpt_path} (not found)")
            continue
        
        print(f"  [Ensemble] Loading {ckpt_path}")
        
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=model_dtype, use_cache=False
        )
        reft_model = pyreft.ReftModel.load(ckpt_path, base_model)
        model = WrappedReftModel(reft_model, intervention_positions, label_ids)
        model.to(device)
        model.eval()
        
        ckpt_logits, ckpt_labels = [], []
        with torch.no_grad():
            for batch in dataloader:
                labels = batch.pop('labels')
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch)
                ckpt_logits.append(logits.float().cpu())
                if all_labels is None:
                    ckpt_labels.append(labels)
        
        ckpt_logits = torch.cat(ckpt_logits, dim=0)
        all_probs_list.append(F.softmax(ckpt_logits, dim=-1).numpy())
        
        if all_labels is None:
            all_labels = torch.cat(ckpt_labels, dim=0).numpy()
        
        del model, reft_model, base_model
        torch.cuda.empty_cache()
    
    if len(all_probs_list) == 0:
        return {"error": "No checkpoints found"}
    
    print(f"  [Ensemble] Using {len(all_probs_list)} checkpoints")
    
    all_probs_stack = np.stack(all_probs_list, axis=0)
    all_probs = all_probs_stack.mean(axis=0)
    
    preds = all_probs.argmax(axis=-1)
    confs = all_probs.max(axis=-1)
    
    acc, ece, avg_conf = calculate_metrics(preds, confs, all_labels)
    nll = compute_nll(all_probs, all_labels)
    
    return {"acc": acc, "ece": ece, "nll": nll, "conf": avg_conf, "n_ckpts": len(all_probs_list)}


# =============================================================================
# Main
# =============================================================================
def main():
    args = parse_args()
    
    model_cfg = get_model_config(args.model)
    dataset_cfg = get_dataset_config(args.dataset)
    
    print("=" * 60)
    print(f"ReFT Baseline Evaluation")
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
        eval_tokenized = eval_data.map(preprocess_fn, batched=True, remove_columns=eval_data.column_names)
    
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    eval_dl = DataLoader(eval_tokenized, collate_fn=collator, batch_size=args.batch_size)
    
    print(f"  Eval samples: {len(eval_data)}, Num choices: {num_choices}")
    
    # Get label token IDs
    label_ids = get_label_tokens(tokenizer, dataset_cfg['type'], num_choices)
    print(f"  Label token IDs: {label_ids}")

    # 2. Load Model
    print("\n[2] Loading Model...")
    ckpt_path = f"{args.checkpoint_dir}/{args.checkpoint_step}"
    
    # 注册 pyvene 模型映射 (Gemma/Qwen 需要)
    register_pyvene_model_mapping(model_cfg['name'])
    
    dtype_str = model_cfg.get('dtype', 'bfloat16')
    model_dtype = torch.bfloat16 if dtype_str == 'bfloat16' else torch.float16
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg['name'], torch_dtype=model_dtype, use_cache=False
    )
    reft_model = pyreft.ReftModel.load(ckpt_path, base_model)
    model = WrappedReftModel(reft_model, args.intervention_positions, label_ids)
    model.to(device)
    
    # 3. Run Evaluations
    results = {}
    
    print("\n" + "="*60)
    print("[1] MAP Evaluation")
    print("="*60)
    results['MAP'] = eval_map(model, eval_dl, device)
    print(f"  ACC: {results['MAP']['acc']:.4f}  ECE: {results['MAP']['ece']:.4f}  NLL: {results['MAP']['nll']:.4f}")
    
    print("\n" + "="*60)
    print("[2] MC Dropout Evaluation")
    print("="*60)
    results['MC_Dropout'] = eval_mc_dropout(model, eval_dl, device, n_samples=args.n_mc_samples)
    print(f"  ACC: {results['MC_Dropout']['acc']:.4f}  ECE: {results['MC_Dropout']['ece']:.4f}  NLL: {results['MC_Dropout']['nll']:.4f}")
    
    print("\n" + "="*60)
    print("[3] Temperature Scaling Evaluation")
    print("="*60)
    results['Temp_Scaling'] = eval_temperature_scaling(model, eval_dl, device)
    print(f"  ACC: {results['Temp_Scaling']['acc']:.4f}  ECE: {results['Temp_Scaling']['ece']:.4f}  NLL: {results['Temp_Scaling']['nll']:.4f}  T: {results['Temp_Scaling']['T']:.4f}")
    
    del model, reft_model, base_model
    torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("[4] Checkpoint Ensemble Evaluation")
    print("="*60)
    results['Ckpt_Ensemble'] = eval_checkpoint_ensemble(
        model_cfg['name'], model_dtype, tokenizer, label_ids,
        eval_dl, device, args.checkpoint_dir, args.ensemble_steps, 
        args.intervention_positions
    )
    if 'error' not in results['Ckpt_Ensemble']:
        print(f"  ACC: {results['Ckpt_Ensemble']['acc']:.4f}  ECE: {results['Ckpt_Ensemble']['ece']:.4f}  NLL: {results['Ckpt_Ensemble']['nll']:.4f}")
    
    # 4. Summary
    print("\n" + "="*60)
    print(f"SUMMARY: {args.model} on {args.dataset}")
    print("="*60)
    print(f"{'Method':<18} {'ACC':>8} {'ECE':>8} {'NLL':>8}")
    print("-" * 44)
    for method, res in results.items():
        if 'error' not in res:
            print(f"{method:<18} {res['acc']:>8.4f} {res['ece']:>8.4f} {res['nll']:>8.4f}")
    print("="*60)
    
    # 5. Save results
    os.makedirs(args.output_dir, exist_ok=True)
    with open(f"{args.output_dir}/baseline_results.json", "w") as f:
        json.dump({
            "model": args.model,
            "dataset": args.dataset,
            "results": results
        }, f, indent=2)
    print(f"\nResults saved to {args.output_dir}/baseline_results.json")


if __name__ == "__main__":
    main()
