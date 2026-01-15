# =============================================================================
# 预下载脚本 - 将所有模型和数据集下载到本地缓存
# 使用: python download_cache.py [--models] [--datasets] [--all]
# =============================================================================

import argparse
import os
os.environ["http_proxy"] ="http://10.127.12.17:3128"
os.environ["https_proxy"] ="http://10.127.12.17:3128"   
os.environ["proxy"] ="http://10.127.12.17:3128"
def download_models():
    """下载所有模型到缓存"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    
    models = [
        # LlaMA 系列 (NousResearch 版本，无需确认)
        ("llama2-7b", "NousResearch/Llama-2-7b-chat-hf"),
        ("llama3-8b", "NousResearch/Meta-Llama-3-8B-Instruct"),
        
        # Mistral (无需确认)
        ("mistral-7b", "mistralai/Mistral-7B-Instruct-v0.2"),
        
        # Qwen 系列 (无需确认)
        ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct"),
        ("qwen3-4b", "Qwen/Qwen3-4B"),
        ("qwen3-8b", "Qwen/Qwen3-8B"),
        
        # Gemma 系列 (需要 HuggingFace 确认，可能失败)
        ("gemma2-2b", "google/gemma-2-2b-it"),
        ("gemma2-9b", "google/gemma-2-9b-it"),
    ]
    
    print("=" * 60)
    print("下载模型 (仅 Tokenizer，完整模型需要 GPU)")
    print("=" * 60)
    
    for key, name in models:
        print(f"\n[{key}] {name}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(name)
            print(f"  ✅ Tokenizer 下载成功")
        except Exception as e:
            print(f"  ❌ 失败: {e}")


def download_datasets():
    """下载所有数据集到缓存"""
    from datasets import load_dataset
    
    datasets = [
        # 常识推理
        ("arc-c", "ai2_arc", "ARC-Challenge"),
        ("arc-e", "ai2_arc", "ARC-Easy"),
        ("obqa", "allenai/openbookqa", "main"),
        ("boolq", "google/boolq", None),
        ("winogrande-s", "allenai/winogrande", "winogrande_s"),
        ("winogrande-m", "allenai/winogrande", "winogrande_m"),
        
        # MMLU 子集
        ("mmlu-cs", "cais/mmlu", "college_computer_science"),
        ("mmlu-law", "cais/mmlu", "professional_law"),
        ("mmlu-health", "cais/mmlu", "clinical_knowledge"),
        
        # CommonsenseQA
        ("csqa", "tau/commonsense_qa", None),
    ]
    
    print("=" * 60)
    print("下载数据集")
    print("=" * 60)
    
    for key, path, name in datasets:
        print(f"\n[{key}] {path}/{name or 'default'}")
        try:
            if name:
                ds = load_dataset(path, name)
            else:
                ds = load_dataset(path)
            print(f"  ✅ 下载成功 - train: {len(ds.get('train', []))}, val: {len(ds.get('validation', ds.get('test', [])))}")
        except Exception as e:
            print(f"  ❌ 失败: {e}")


def download_full_model(model_name):
    """下载完整模型 (需要 GPU 内存)"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    
    print(f"\n下载完整模型: {model_name}")
    print("注意: 这需要大量内存和时间")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        print(f"✅ 完整模型下载成功")
        del model  # 释放内存
    except Exception as e:
        print(f"❌ 失败: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="预下载模型和数据集")
    parser.add_argument("--models", action="store_true", help="下载所有模型 (仅 tokenizer)")
    parser.add_argument("--datasets", action="store_true", help="下载所有数据集")
    parser.add_argument("--all", action="store_true", help="下载所有模型和数据集")
    parser.add_argument("--full-model", type=str, help="下载完整模型权重")
    
    args = parser.parse_args()
    
    if args.full_model:
        download_full_model(args.full_model)
    elif args.all or (not args.models and not args.datasets):
        download_models()
        download_datasets()
    else:
        if args.models:
            download_models()
        if args.datasets:
            download_datasets()
    
    print("\n" + "=" * 60)
    print("下载完成!")
    print("=" * 60)
