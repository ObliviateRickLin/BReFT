# ReFT Benchmark 实验框架

支持多模型、多数据集的 ReFT + Laplace 实验框架。

## 📁 文件结构

```
benchmark/
├── experiment_config.py  # 模型和数据集配置
├── data_utils.py         # 数据预处理模块
├── download_cache.py     # 预下载模型和数据集
├── train.py              # ReFT MAP 训练 (带 dropout=0.1)
├── baseline.py           # Baseline 评估 (MC Dropout/Temp Scaling/Ensemble)
├── laplace.py            # ReFT Laplace K-FAC 评估
└── run_experiments.py    # 批量实验运行器
```

## 🤖 支持的模型

| Key | Model | 需确认? |
|-----|-------|--------|
| `llama2-7b` | NousResearch/Llama-2-7b-chat-hf | ❌ |
| `llama3-8b` | NousResearch/Meta-Llama-3-8B-Instruct | ❌ |
| `mistral-7b` | mistralai/Mistral-7B-Instruct-v0.2 | ❌ |
| `qwen2.5-7b` | Qwen/Qwen2.5-7B-Instruct | ❌ |
| `qwen3-4b` | Qwen/Qwen3-4B | ❌ |
| `qwen3-8b` | Qwen/Qwen3-8B | ❌ |
| `gemma2-2b` | google/gemma-2-2b-it | ⚠️ 需要 |
| `gemma2-9b` | google/gemma-2-9b-it | ⚠️ 需要 |

## 📊 支持的数据集

| Key | Dataset | 类型 |
|-----|---------|------|
| `arc-c` | ARC-Challenge | 4选1 |
| `arc-e` | ARC-Easy | 4选1 |
| `obqa` | OpenBookQA | 4选1 |
| `boolq` | BoolQ | True/False |
| `winogrande-s` | Winogrande (small) | 2选1 |
| `winogrande-m` | Winogrande (medium) | 2选1 |
| `mmlu-cs` | MMLU Computer Science | 4选1 |
| `mmlu-law` | MMLU Law | 4选1 |
| `mmlu-health` | MMLU Health | 4选1 |
| `csqa` | CommonsenseQA | 5选1 |

## 🚀 使用方法

### 0. 预下载模型和数据集

```bash
python download_cache.py --all
```

### 1. 训练

```bash
python train.py --model llama2-7b --dataset arc-c
```

### 2. Baseline 评估

```bash
python baseline.py --model llama2-7b --dataset arc-c
```

### 3. Laplace 评估

```bash
python laplace.py --model llama2-7b --dataset arc-c
```

### 4. 批量运行

```bash
# 查看所有预设配置
python run_experiments.py --list

# 使用预设配置
python run_experiments.py --preset new_models_7b

# 自定义实验矩阵
python run_experiments.py --models llama3-8b qwen3-8b --datasets arc-c obqa
```

## 📋 预设配置

| Preset | 描述 |
|--------|------|
| `paper_baseline` | 复现论文 (LlaMA-2 on 6 datasets) |
| `new_models_7b` | 测试新 7B 模型 |
| `small_models` | 测试小模型 (2-4B) |
| `full_matrix` | 完整测试矩阵 |

## 📈 输出

- 训练结果: `./outputs/{model}_{dataset}/`
- Baseline 结果: `./outputs_baselines/{model}_{dataset}/baseline_results.json`
- Laplace 结果: `./outputs_laplace/{model}_{dataset}/laplace_results.json`

