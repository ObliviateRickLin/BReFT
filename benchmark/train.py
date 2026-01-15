# =============================================================================
# ReFT 训练脚本 (支持多模型、多数据集)
# 使用: python train.py --model llama2-7b --dataset arc-c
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
    AutoTokenizer,
    DataCollatorWithPadding,
    get_scheduler,
)

# 添加父目录到 path 以导入 pyreft
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyreft
from pyreft.dataset import get_intervention_locations
from accelerate import Accelerator
from accelerate.utils import set_seed

# Local imports
from experiment_config import get_model_config, get_dataset_config, MODELS, DATASETS
from data_utils import load_tokenizer, get_label_tokens, get_dataset_and_preprocess, register_pyvene_model_mapping

# =============================================================================
# [Patch] Fix PyReFT broken __str__
# =============================================================================
import pyvene.models.intervenable_base
def safe_str(self):
    return f"<{self.__class__.__name__} (Patched)>"
pyvene.models.intervenable_base.BaseModel.__str__ = safe_str


# =============================================================================
# CLI Arguments
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="ReFT MAP Training")
    
    # Model & Dataset
    parser.add_argument("--model", type=str, default="llama2-7b",
                        choices=list(MODELS.keys()),
                        help="Model key from experiment_config.py")
    parser.add_argument("--dataset", type=str, default="arc-c",
                        choices=list(DATASETS.keys()),
                        help="Dataset key from experiment_config.py")
    
    # Training
    parser.add_argument("--max_length", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_train_steps", type=int, default=10000)
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--lr_scheduler_type", type=str, default="linear")
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=21)
    
    # ReFT
    parser.add_argument("--intervention_positions", type=str, default="f3+l2")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate (use 0.1 for MC Dropout)")
    
    # Output
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory. Default: ./outputs/{model}_{dataset}")
    
    args = parser.parse_args()
    
    # Default output dir
    if args.output_dir is None:
        args.output_dir = f"./outputs/{args.model}_{args.dataset}"
    
    return args


# =============================================================================
# Helper Functions
# =============================================================================
def calculate_metrics(preds, confs, labels, n_bins=10):
    p = np.array(preds); c = np.array(confs); l = np.array(labels)
    acc = np.mean(p == l)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (c > bin_boundaries[i]) & (c <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            ece += np.abs(np.mean(p[mask] == l[mask]) - np.mean(c[mask])) * np.mean(mask)
    return float(acc), float(ece), float(np.mean(c))


class WrappedReftModel(nn.Module):
    """ReFT Wrapper with configurable label tokens"""
    def __init__(self, reft_model, intervention_params, label_ids):
        super().__init__()
        self.reft_model = reft_model
        
        self.first_n = int(intervention_params.split('+')[0][1:])
        self.last_n = int(intervention_params.split('+')[1][1:])
        
        # Use provided label IDs (supports different num_choices)
        self.id_list = label_ids
        self.num_interventions = len(reft_model.interventions)
    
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

        outputs = self.reft_model(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            unit_locations={"sources->base": (None, target_unit_locations)}
        )
        
        if isinstance(outputs, tuple):
            intervened_output = outputs[1]
        else:
            intervened_output = outputs
        logits = intervened_output.logits if hasattr(intervened_output, "logits") else intervened_output
        
        return logits[:, -1, self.id_list]


def run_evaluation(model, dataloader, accelerator, name="Model"):
    """Standard MAP Evaluation"""
    model.eval()
    preds, labels, confs = [], [], []
    
    for batch in tqdm(dataloader, desc=f"Eval {name}", disable=not accelerator.is_local_main_process):
        batch_labels = batch.pop('labels')
        
        with torch.no_grad():
            logits = model(**batch)
            probs = torch.softmax(logits, dim=-1)
            
        p = probs.argmax(dim=-1)
        c = probs.max(dim=-1).values
        
        preds.extend(p.float().cpu().numpy())
        labels.extend(batch_labels.float().cpu().numpy())
        confs.extend(c.float().cpu().numpy())

    acc, ece, avg_conf = calculate_metrics(preds, confs, labels)
    print(f"  [{name}] ACC: {acc:.4f} | ECE: {ece:.4f} | Conf: {avg_conf:.4f}")
    return {"acc": acc, "ece": ece, "conf": avg_conf}


# =============================================================================
# Main
# =============================================================================
def main():
    args = parse_args()
    
    # Get configs
    model_cfg = get_model_config(args.model)
    dataset_cfg = get_dataset_config(args.dataset)
    
    print("=" * 60)
    print(f"ReFT Training")
    print(f"  Model: {args.model} -> {model_cfg['name']}")
    print(f"  Dataset: {args.dataset} -> {dataset_cfg['path']}")
    print(f"  Output: {args.output_dir}")
    print("=" * 60)
    
    accelerator = Accelerator(mixed_precision="bf16")
    set_seed(args.seed)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    # 1. Data
    print("\n[1] Loading Data...")
    tokenizer = load_tokenizer(model_cfg['name'])
    
    train_data, eval_data, preprocess_fn, num_choices = get_dataset_and_preprocess(
        args.dataset, tokenizer, args.max_length
    )
    
    with accelerator.main_process_first():
        train_tokenized = train_data.map(preprocess_fn, batched=True, remove_columns=train_data.column_names)
        eval_tokenized = eval_data.map(preprocess_fn, batched=True, remove_columns=eval_data.column_names)
    
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(train_tokenized, shuffle=True, collate_fn=collator, batch_size=args.batch_size)
    eval_loader = DataLoader(eval_tokenized, collate_fn=collator, batch_size=args.batch_size)
    
    print(f"  Train: {len(train_data)} samples, Eval: {len(eval_data)} samples")
    print(f"  Num choices: {num_choices}")

    # 2. Model
    print("\n[2] Loading Model...")
    
    # 注册 pyvene 模型映射 (Gemma/Qwen 需要)
    register_pyvene_model_mapping(model_cfg['name'])
    
    # Determine dtype
    dtype_str = model_cfg.get('dtype', 'bfloat16')
    dtype = torch.bfloat16 if dtype_str == 'bfloat16' else torch.float16
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg['name'], torch_dtype=dtype, use_cache=False
    )
    
    # Get hidden size
    if hasattr(base_model.config, 'hidden_size'):
        hidden_size = base_model.config.hidden_size
    else:
        hidden_size = base_model.config.n_embd  # GPT-2 style
    
    # ReFT config
    low_rank_dim = 4
    cfg = pyreft.ReftConfig(representations=[{
        "layer": l, "component": "block_output",
        "low_rank_dimension": low_rank_dim,
        "intervention": pyreft.LoreftIntervention(
            embed_dim=hidden_size, 
            low_rank_dimension=low_rank_dim,
            dropout=args.dropout  # Use CLI argument (default 0.0)
        )
    } for l in range(base_model.config.num_hidden_layers)])
    
    reft_model = pyreft.get_reft_model(base_model, cfg)
    reft_model.print_trainable_parameters()
    
    # Get label token IDs
    label_ids = get_label_tokens(tokenizer, dataset_cfg['type'], num_choices)
    print(f"  Label token IDs: {label_ids}")
    
    model = WrappedReftModel(reft_model, args.intervention_positions, label_ids)

    # 3. Optimizer & Scheduler
    print("\n[3] Setting up Optimizer...")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    lr_scheduler = get_scheduler(
        args.lr_scheduler_type, optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps, num_training_steps=args.max_train_steps
    )
    
    n_params = sum(p.numel() for p in trainable_params)
    print(f"  Trainable parameters: {n_params:,}")

    # 4. Prepare with accelerator
    model, optimizer, train_loader, eval_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, eval_loader, lr_scheduler
    )

    # 5. Training Loop
    print("\n[4] Starting Training...")
    results_log = []
    
    # Step 0 评估
    print("\n[Step 0] Initial Evaluation")
    eval_result = run_evaluation(model, eval_loader, accelerator, "Step 0")
    results_log.append({"step": 0, **eval_result})
    
    model.train()
    global_step = 0
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    
    while global_step < args.max_train_steps:
        for batch in train_loader:
            if global_step >= args.max_train_steps:
                break
            
            batch_labels = batch.pop('labels')
            logits = model(**batch)
            loss = nn.functional.cross_entropy(logits, batch_labels)
            
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            
            global_step += 1
            progress_bar.update(1)
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            # Periodic evaluation and save
            if global_step % args.eval_steps == 0:
                print(f"\n--- Step {global_step} ---")
                eval_result = run_evaluation(model, eval_loader, accelerator, f"Step {global_step}")
                results_log.append({"step": global_step, **eval_result})
                
                # Save checkpoint
                ckpt_path = f"{args.output_dir}/step_{global_step}"
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    unwrapped = accelerator.unwrap_model(model)
                    unwrapped.reft_model.save(ckpt_path)
                    print(f"  Saved checkpoint: {ckpt_path}")
                
                model.train()

    # 6. Final save
    print("\n[5] Saving Final Checkpoint...")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        final_path = f"{args.output_dir}/final"
        unwrapped.reft_model.save(final_path)
        print(f"  Saved: {final_path}")
        
        # Final evaluation
        eval_result = run_evaluation(model, eval_loader, accelerator, "Final")
        results_log.append({"step": global_step, **eval_result})
        
        # Save results log
        with open(f"{args.output_dir}/train_results.json", "w") as f:
            json.dump({
                "model": args.model,
                "dataset": args.dataset,
                "results": results_log
            }, f, indent=2)
        print(f"  Saved: {args.output_dir}/train_results.json")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
