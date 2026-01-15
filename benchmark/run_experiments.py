# =============================================================================
# 批量实验运行脚本
# 支持多模型、多数据集的完整实验流程
# =============================================================================

import os
import sys
import argparse
import subprocess
from datetime import datetime

# 导入配置
from experiment_config import MODELS, DATASETS, get_model_config, get_dataset_config, print_available_configs


def run_experiment(model_key, dataset_key, mode="all", dry_run=False):
    """
    运行单个实验 (训练 + 评估)
    
    Args:
        model_key: 模型键名 (如 'llama2-7b')
        dataset_key: 数据集键名 (如 'arc-c')
        mode: 'train', 'eval', 'all'
        dry_run: 只打印命令不执行
    """
    model_cfg = get_model_config(model_key)
    dataset_cfg = get_dataset_config(dataset_key)
    
    # 输出目录
    output_dir = f"./outputs/{model_key}_{dataset_key}"
    
    print(f"\n{'='*60}")
    print(f"🚀 Experiment: {model_key} on {dataset_key}")
    print(f"   Model: {model_cfg['name']}")
    print(f"   Dataset: {dataset_cfg['path']}/{dataset_cfg['name'] or 'default'}")
    print(f"   Output: {output_dir}")
    print(f"{'='*60}")
    
    # 训练命令
    if mode in ['train', 'all']:
        train_cmd = [
            "python", "train.py",  # 使用 benchmark/train.py
            "--model", model_key,
            "--dataset", dataset_key,
            "--output_dir", output_dir,
            "--max_length", str(model_cfg['max_length']),
        ]
        
        print(f"\n[TRAIN] {' '.join(train_cmd)}")
        if not dry_run:
            result = subprocess.run(train_cmd, capture_output=False)
            if result.returncode != 0:
                print(f"[ERROR] Training failed for {model_key} on {dataset_key}")
                return False
    
    # 评估命令 (MAP + Baselines)
    if mode in ['eval', 'all']:
        eval_cmd = [
            "python", "baseline.py",  # 使用 benchmark/baseline.py
            "--model", model_key,
            "--dataset", dataset_key,
            "--checkpoint_dir", output_dir,
        ]
        
        print(f"\n[EVAL] {' '.join(eval_cmd)}")
        if not dry_run:
            result = subprocess.run(eval_cmd, capture_output=False)
            if result.returncode != 0:
                print(f"[ERROR] Evaluation failed for {model_key} on {dataset_key}")
                return False
    
    # Laplace 评估命令
    if mode in ['laplace', 'all']:
        laplace_cmd = [
            "python", "laplace_eval.py",  # 使用 benchmark/laplace_eval.py
            "--model", model_key,
            "--dataset", dataset_key,
            "--checkpoint_dir", output_dir,
        ]
        
        print(f"\n[LAPLACE] {' '.join(laplace_cmd)}")
        if not dry_run:
            result = subprocess.run(laplace_cmd, capture_output=False)
            if result.returncode != 0:
                print(f"[ERROR] Laplace evaluation failed for {model_key} on {dataset_key}")
                return False
    
    return True


def run_experiment_matrix(models, datasets, mode="all", dry_run=False):
    """运行模型×数据集的完整实验矩阵"""
    
    results = {}
    total = len(models) * len(datasets)
    current = 0
    
    print(f"\n{'#'*60}")
    print(f"# 实验矩阵: {len(models)} 模型 × {len(datasets)} 数据集 = {total} 实验")
    print(f"# 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}")
    
    for model_key in models:
        for dataset_key in datasets:
            current += 1
            print(f"\n[{current}/{total}] {model_key} × {dataset_key}")
            
            success = run_experiment(model_key, dataset_key, mode=mode, dry_run=dry_run)
            results[(model_key, dataset_key)] = success
    
    # 打印结果汇总
    print(f"\n{'#'*60}")
    print(f"# 实验完成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}")
    
    success_count = sum(results.values())
    print(f"\n成功: {success_count}/{total}")
    
    if success_count < total:
        print("\n失败的实验:")
        for (m, d), success in results.items():
            if not success:
                print(f"  - {m} × {d}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="批量运行 ReFT-Laplace 实验")
    parser.add_argument("--models", nargs="+", default=["llama2-7b"],
                        help="要测试的模型列表")
    parser.add_argument("--datasets", nargs="+", default=["arc-c"],
                        help="要测试的数据集列表")
    parser.add_argument("--mode", choices=["train", "eval", "laplace", "all"], default="all",
                        help="运行模式")
    parser.add_argument("--preset", choices=["paper_baseline", "new_models_7b", "small_models", "full_matrix"],
                        help="使用预设配置")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印命令不执行")
    parser.add_argument("--list", action="store_true",
                        help="列出所有可用配置")
    
    args = parser.parse_args()
    
    if args.list:
        print_available_configs()
        return
    
    # 使用预设或自定义配置
    if args.preset:
        from experiment_config import EXPERIMENT_CONFIGS
        cfg = EXPERIMENT_CONFIGS[args.preset]
        models = cfg["models"]
        datasets = cfg["datasets"]
    else:
        models = args.models
        datasets = args.datasets
    
    # 验证配置
    for m in models:
        if m not in MODELS:
            print(f"[ERROR] Unknown model: {m}")
            print(f"Available: {list(MODELS.keys())}")
            return
    
    for d in datasets:
        if d not in DATASETS:
            print(f"[ERROR] Unknown dataset: {d}")
            print(f"Available: {list(DATASETS.keys())}")
            return
    
    # 运行实验
    run_experiment_matrix(models, datasets, mode=args.mode, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
