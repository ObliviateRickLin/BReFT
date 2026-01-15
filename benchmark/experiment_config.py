# =============================================================================
# 实验配置文件 - 模型和数据集
# =============================================================================

# 支持的模型列表
# 注意：部分模型需要在 HuggingFace 点击确认协议才能下载
# 使用 NousResearch 版本可以跳过确认步骤

MODELS = {
    # LlaMA 系列 (NousResearch 版本，无需确认)
    "llama2-7b": {
        "name": "NousResearch/Llama-2-7b-chat-hf",
        "dtype": "bfloat16",
        "max_length": 300,
    },
    "llama3-8b": {
        "name": "NousResearch/Meta-Llama-3-8B-Instruct",  # NousResearch 版本，无需确认
        "dtype": "bfloat16",
        "max_length": 300,
    },
    
    # Mistral 系列 (无需确认)
    "mistral-7b": {
        "name": "mistralai/Mistral-7B-Instruct-v0.2",
        "dtype": "bfloat16",
        "max_length": 300,
    },
    
    # Qwen 系列 (无需确认)
    "qwen2.5-7b": {
        "name": "Qwen/Qwen2.5-7B-Instruct",
        "dtype": "bfloat16",
        "max_length": 300,
    },
    "qwen3-4b": {
        "name": "Qwen/Qwen3-4B",
        "dtype": "bfloat16",
        "max_length": 300,
    },
    "qwen3-8b": {
        "name": "Qwen/Qwen3-8B",
        "dtype": "bfloat16",
        "max_length": 300,
    },
    
    # Gemma 系列 (需要 HuggingFace 确认)
    # 如果无法访问，可考虑使用其他模型
    "gemma2-2b": {
        "name": "google/gemma-2-2b-it",
        "dtype": "bfloat16",
        "max_length": 300,
        "gated": True,  # 需要确认协议
    },
    "gemma2-9b": {
        "name": "google/gemma-2-9b-it",
        "dtype": "bfloat16",
        "max_length": 300,
        "gated": True,  # 需要确认协议
    },
}

# 支持的数据集列表
DATASETS = {
    # 常识推理
    "arc-c": {
        "path": "ai2_arc",
        "name": "ARC-Challenge",
        "type": "mcq",  # multiple choice question
        "num_choices": 4,
    },
    "arc-e": {
        "path": "ai2_arc",
        "name": "ARC-Easy",
        "type": "mcq",
        "num_choices": 4,
    },
    "obqa": {
        "path": "allenai/openbookqa",
        "name": "main",
        "type": "mcq",
        "num_choices": 4,
    },
    "boolq": {
        "path": "google/boolq",
        "name": None,
        "type": "binary",  # True/False
        "num_choices": 2,
    },
    "winogrande-s": {
        "path": "allenai/winogrande",
        "name": "winogrande_s",
        "type": "mcq",
        "num_choices": 2,
    },
    "winogrande-m": {
        "path": "allenai/winogrande",
        "name": "winogrande_m",
        "type": "mcq",
        "num_choices": 2,
    },
    
    # MMLU 子集 (OOD 测试)
    "mmlu-cs": {
        "path": "cais/mmlu",
        "name": "college_computer_science",
        "type": "mcq",
        "num_choices": 4,
    },
    "mmlu-law": {
        "path": "cais/mmlu",
        "name": "professional_law",
        "type": "mcq",
        "num_choices": 4,
    },
    "mmlu-health": {
        "path": "cais/mmlu",
        "name": "clinical_knowledge",
        "type": "mcq",
        "num_choices": 4,
    },
    
    # CommonsenseQA
    "csqa": {
        "path": "tau/commonsense_qa",
        "name": None,
        "type": "mcq",
        "num_choices": 5,
    },
}

# 实验配置模板
EXPERIMENT_CONFIGS = {
    # 论文复现 (LlaMA-2 on 常识推理)
    "paper_baseline": {
        "models": ["llama2-7b"],
        "datasets": ["arc-c", "arc-e", "obqa", "boolq", "winogrande-s", "winogrande-m"],
    },
    
    # 新模型测试 (7B 级别)
    "new_models_7b": {
        "models": ["llama3-8b", "mistral-7b", "qwen2.5-7b", "qwen3-8b", "gemma2-9b"],
        "datasets": ["arc-c", "obqa"],
    },
    
    # 小模型测试 (2-4B 级别)
    "small_models": {
        "models": ["qwen3-4b", "gemma2-2b"],
        "datasets": ["arc-c", "obqa"],
    },
    
    # 完整测试矩阵
    "full_matrix": {
        "models": ["llama2-7b", "llama3-8b", "mistral-7b", "qwen3-8b", "gemma2-9b"],
        "datasets": ["arc-c", "arc-e", "obqa", "boolq"],
    },
    
    # OOD 泛化测试
    "ood_eval": {
        "train_dataset": "obqa",  # 训练集
        "eval_datasets": ["arc-c", "arc-e", "mmlu-cs", "mmlu-law", "mmlu-health"],
    },
}


def get_model_config(model_key):
    """获取模型配置"""
    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}. Available: {list(MODELS.keys())}")
    return MODELS[model_key]


def get_dataset_config(dataset_key):
    """获取数据集配置"""
    if dataset_key not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_key}. Available: {list(DATASETS.keys())}")
    return DATASETS[dataset_key]


def print_available_configs():
    """打印所有可用配置"""
    print("=" * 60)
    print("Available Models:")
    print("=" * 60)
    for key, cfg in MODELS.items():
        print(f"  {key:<15} -> {cfg['name']}")
    
    print("\n" + "=" * 60)
    print("Available Datasets:")
    print("=" * 60)
    for key, cfg in DATASETS.items():
        print(f"  {key:<15} -> {cfg['path']}/{cfg['name'] or 'default'}")
    
    print("\n" + "=" * 60)
    print("Experiment Configs:")
    print("=" * 60)
    for key, cfg in EXPERIMENT_CONFIGS.items():
        if "models" in cfg:
            print(f"  {key}:")
            print(f"    Models: {cfg['models']}")
            print(f"    Datasets: {cfg['datasets']}")


if __name__ == "__main__":
    print_available_configs()
