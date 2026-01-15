# =============================================================================
# 数据预处理模块 - 支持多模型、多数据集
# =============================================================================

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def register_pyvene_model_mapping(model_name):
    """
    为 pyvene 注册模型的 block_output 映射
    大多数 LLaMA/Mistral 模型已内置支持，但 Gemma/Qwen 可能需要显式注册
    """
    import pyvene as pv
    import transformers
    
    # Gemma 系列需要显式注册
    if "gemma" in model_name.lower():
        try:
            # Gemma 用于 CausalLM
            pv.type_to_module_mapping[transformers.GemmaForCausalLM] = {
                "block_output": ("model.layers[%s]", pv.models.constants.CONST_OUTPUT_HOOK),
            }
            pv.type_to_dimension_mapping[transformers.GemmaForCausalLM] = {
                "block_output": ("hidden_size",),
            }
        except AttributeError:
            pass  # 如果模型类不存在，忽略
        
        try:
            # Gemma2 用于 CausalLM
            pv.type_to_module_mapping[transformers.Gemma2ForCausalLM] = {
                "block_output": ("model.layers[%s]", pv.models.constants.CONST_OUTPUT_HOOK),
            }
            pv.type_to_dimension_mapping[transformers.Gemma2ForCausalLM] = {
                "block_output": ("hidden_size",),
            }
        except AttributeError:
            pass
    
    # Qwen 系列
    elif "qwen" in model_name.lower():
        try:
            pv.type_to_module_mapping[transformers.Qwen2ForCausalLM] = {
                "block_output": ("model.layers[%s]", pv.models.constants.CONST_OUTPUT_HOOK),
            }
            pv.type_to_dimension_mapping[transformers.Qwen2ForCausalLM] = {
                "block_output": ("hidden_size",),
            }
        except AttributeError:
            pass
    
    # LLaMA/Mistral 使用默认配置 (pyvene 已内置)


def load_tokenizer(model_name, padding_side='left'):
    """加载 tokenizer 并配置 padding"""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, padding_side=padding_side)
    
    # 设置 pad token
    if tokenizer.pad_token is None:
        if tokenizer.bos_token:
            tokenizer.pad_token = tokenizer.bos_token
        elif tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    tokenizer.model_max_length = 4096
    return tokenizer


def get_label_tokens(tokenizer, dataset_type, num_choices=4):
    """获取标签对应的 token IDs"""
    if dataset_type == "binary":
        # True/False 或 Yes/No
        return [
            tokenizer.encode('True', add_special_tokens=False)[-1],
            tokenizer.encode('False', add_special_tokens=False)[-1],
        ]
    elif num_choices == 2:
        return [
            tokenizer.encode('1', add_special_tokens=False)[-1],
            tokenizer.encode('2', add_special_tokens=False)[-1],
        ]
    elif num_choices == 4:
        return [
            tokenizer.encode('A', add_special_tokens=False)[-1],
            tokenizer.encode('B', add_special_tokens=False)[-1],
            tokenizer.encode('C', add_special_tokens=False)[-1],
            tokenizer.encode('D', add_special_tokens=False)[-1],
        ]
    elif num_choices == 5:
        return [
            tokenizer.encode('A', add_special_tokens=False)[-1],
            tokenizer.encode('B', add_special_tokens=False)[-1],
            tokenizer.encode('C', add_special_tokens=False)[-1],
            tokenizer.encode('D', add_special_tokens=False)[-1],
            tokenizer.encode('E', add_special_tokens=False)[-1],
        ]
    else:
        raise ValueError(f"Unsupported num_choices: {num_choices}")


# =============================================================================
# 数据集加载和预处理
# =============================================================================

def load_arc_dataset(split, dataset_name="ARC-Challenge"):
    """加载 ARC 数据集"""
    raw = load_dataset("ai2_arc", dataset_name)
    data = raw[split].filter(lambda x: len(x['choices']['label']) == 4)
    return data


def load_obqa_dataset(split):
    """加载 OpenBookQA 数据集"""
    raw = load_dataset("allenai/openbookqa", "main")
    return raw[split]


def load_boolq_dataset(split):
    """加载 BoolQ 数据集"""
    raw = load_dataset("google/boolq")
    return raw[split]


def load_winogrande_dataset(split, size="winogrande_s"):
    """加载 Winogrande 数据集"""
    raw = load_dataset("allenai/winogrande", size)
    return raw[split]


def load_mmlu_dataset(split, subject):
    """加载 MMLU 子集"""
    raw = load_dataset("cais/mmlu", subject)
    return raw[split]


def load_csqa_dataset(split):
    """加载 CommonsenseQA 数据集"""
    raw = load_dataset("tau/commonsense_qa")
    return raw[split]


# =============================================================================
# 预处理函数 (根据数据集格式)
# =============================================================================

def preprocess_arc(examples, tokenizer, max_length=300):
    """ARC/OBQA 预处理"""
    bs = len(examples['question'])
    input_texts, labels = [], []
    label_map = {"A":0, "B":1, "C":2, "D":3, "1":0, "2":1, "3":2, "4":3}
    
    for i in range(bs):
        c_texts = examples['choices'][i]['text']
        c_labels = examples['choices'][i]['label']
        
        # 格式化选项
        formatted_choices = []
        for t in c_texts:
            # t = t.strip()  # [NOTE] Disabled to match reft_train.py behavior
            if t and not t.endswith('.'):
                t = t + '.'
            if t:
                # 注意：如果 t 以空格开头，reft_train.py 不会去除空格，upper() 会作用于空格
                t = t[0].upper() + t[1:]
            formatted_choices.append(t)
        
        choices_str = ' '.join([f'{l}. {t}' for l, t in zip(c_labels, formatted_choices)])
        prompt = f"Select one of the choices that answers the following question: {examples['question'][i]} Choices: {choices_str} Answer:"
        input_texts.append(prompt)
        labels.append(label_map.get(examples['answerKey'][i], -1))
    
    result = tokenizer(input_texts, padding="max_length", max_length=max_length, truncation=True)
    result["labels"] = labels
    return result


def preprocess_obqa(examples, tokenizer, max_length=300):
    """OpenBookQA 预处理"""
    bs = len(examples['question_stem'])
    input_texts, labels = [], []
    label_map = {"A":0, "B":1, "C":2, "D":3}
    
    for i in range(bs):
        c_texts = examples['choices'][i]['text']
        c_labels = examples['choices'][i]['label']
        
        formatted_choices = []
        for t in c_texts:
            # t = t.strip() # [NOTE] Disabled to match reft_train.py behavior
            if t and not t.endswith('.'):
                t = t + '.'
            if t:
                # 注意：如果 t 以空格开头，保留空格
                t = t[0].upper() + t[1:]
            formatted_choices.append(t)
        
        choices_str = ' '.join([f'{l}. {t}' for l, t in zip(c_labels, formatted_choices)])
        prompt = f"Select one of the choices that answers the following question: {examples['question_stem'][i]} Choices: {choices_str} Answer:"
        input_texts.append(prompt)
        labels.append(label_map.get(examples['answerKey'][i], 0))
    
    result = tokenizer(input_texts, padding="max_length", max_length=max_length, truncation=True)
    result["labels"] = labels
    return result


def preprocess_boolq(examples, tokenizer, max_length=300):
    """BoolQ 预处理"""
    bs = len(examples['question'])
    input_texts, labels = [], []
    
    for i in range(bs):
        passage = examples['passage'][i]
        question = examples['question'][i]
        prompt = f"Passage: {passage}\nQuestion: {question}\nAnswer (True or False):"
        input_texts.append(prompt)
        labels.append(1 if examples['answer'][i] else 0)  # True=1, False=0
    
    result = tokenizer(input_texts, padding="max_length", max_length=max_length, truncation=True)
    result["labels"] = labels
    return result


def preprocess_winogrande(examples, tokenizer, max_length=300):
    """Winogrande 预处理"""
    bs = len(examples['sentence'])
    input_texts, labels = [], []
    
    for i in range(bs):
        sentence = examples['sentence'][i]
        option1 = examples['option1'][i]
        option2 = examples['option2'][i]
        prompt = f"Choose the correct option to fill in the blank:\n{sentence}\n1. {option1}\n2. {option2}\nAnswer:"
        input_texts.append(prompt)
        # answer is "1" or "2"
        labels.append(int(examples['answer'][i]) - 1)  # "1"->0, "2"->1
    
    result = tokenizer(input_texts, padding="max_length", max_length=max_length, truncation=True)
    result["labels"] = labels
    return result


def preprocess_mmlu(examples, tokenizer, max_length=300):
    """MMLU 预处理"""
    bs = len(examples['question'])
    input_texts, labels = [], []
    
    for i in range(bs):
        question = examples['question'][i]
        choices = examples['choices'][i]
        
        choices_str = ' '.join([f'{chr(65+j)}. {c}' for j, c in enumerate(choices)])
        prompt = f"Question: {question}\nChoices: {choices_str}\nAnswer:"
        input_texts.append(prompt)
        labels.append(examples['answer'][i])  # 0-3
    
    result = tokenizer(input_texts, padding="max_length", max_length=max_length, truncation=True)
    result["labels"] = labels
    return result


def preprocess_csqa(examples, tokenizer, max_length=300):
    """CommonsenseQA 预处理"""
    bs = len(examples['question'])
    input_texts, labels = [], []
    label_map = {"A":0, "B":1, "C":2, "D":3, "E":4}
    
    for i in range(bs):
        question = examples['question'][i]
        c_labels = examples['choices'][i]['label']
        c_texts = examples['choices'][i]['text']
        
        choices_str = ' '.join([f'{l}. {t}' for l, t in zip(c_labels, c_texts)])
        prompt = f"Question: {question}\nChoices: {choices_str}\nAnswer:"
        input_texts.append(prompt)
        labels.append(label_map.get(examples['answerKey'][i], 0))
    
    result = tokenizer(input_texts, padding="max_length", max_length=max_length, truncation=True)
    result["labels"] = labels
    return result


# =============================================================================
# 统一接口
# =============================================================================

def get_dataset_and_preprocess(dataset_key, tokenizer, max_length=300):
    """
    根据 dataset_key 返回数据集和预处理函数
    
    Returns:
        train_data, eval_data, preprocess_fn, num_choices
    """
    from experiment_config import DATASETS
    
    cfg = DATASETS.get(dataset_key)
    if cfg is None:
        raise ValueError(f"Unknown dataset: {dataset_key}")
    
    dataset_path = cfg['path']
    dataset_name = cfg['name']
    dataset_type = cfg['type']
    num_choices = cfg['num_choices']
    
    # 加载数据
    if dataset_key in ['arc-c', 'arc-e']:
        train_data = load_arc_dataset('train', dataset_name)
        eval_data = load_arc_dataset('validation', dataset_name)
        preprocess_fn = lambda ex: preprocess_arc(ex, tokenizer, max_length)
    
    elif dataset_key == 'obqa':
        train_data = load_obqa_dataset('train')
        eval_data = load_obqa_dataset('validation')
        preprocess_fn = lambda ex: preprocess_obqa(ex, tokenizer, max_length)
    
    elif dataset_key == 'boolq':
        train_data = load_boolq_dataset('train')
        eval_data = load_boolq_dataset('validation')
        preprocess_fn = lambda ex: preprocess_boolq(ex, tokenizer, max_length)
    
    elif dataset_key.startswith('winogrande'):
        size = dataset_name
        train_data = load_winogrande_dataset('train', size)
        eval_data = load_winogrande_dataset('validation', size)
        preprocess_fn = lambda ex: preprocess_winogrande(ex, tokenizer, max_length)
    
    elif dataset_key.startswith('mmlu'):
        train_data = load_mmlu_dataset('test', dataset_name)  # MMLU uses test as eval
        eval_data = load_mmlu_dataset('validation', dataset_name)
        preprocess_fn = lambda ex: preprocess_mmlu(ex, tokenizer, max_length)
    
    elif dataset_key == 'csqa':
        train_data = load_csqa_dataset('train')
        eval_data = load_csqa_dataset('validation')
        preprocess_fn = lambda ex: preprocess_csqa(ex, tokenizer, max_length)
    
    else:
        raise ValueError(f"No preprocessing defined for dataset: {dataset_key}")
    
    return train_data, eval_data, preprocess_fn, num_choices


def prepare_dataloaders(dataset_key, tokenizer, batch_size=4, max_length=300, num_workers=0):
    """
    准备 DataLoader
    
    Returns:
        train_loader, eval_loader, num_choices
    """
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding
    
    train_data, eval_data, preprocess_fn, num_choices = get_dataset_and_preprocess(
        dataset_key, tokenizer, max_length
    )
    
    # 预处理
    train_tokenized = train_data.map(preprocess_fn, batched=True, remove_columns=train_data.column_names)
    eval_tokenized = eval_data.map(preprocess_fn, batched=True, remove_columns=eval_data.column_names)
    
    # DataLoader
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(train_tokenized, shuffle=True, collate_fn=collator, 
                               batch_size=batch_size, num_workers=num_workers)
    eval_loader = DataLoader(eval_tokenized, collate_fn=collator, 
                              batch_size=batch_size, num_workers=num_workers)
    
    return train_loader, eval_loader, num_choices


if __name__ == "__main__":
    # 测试
    from experiment_config import print_available_configs
    print_available_configs()
    
    print("\n" + "="*60)
    print("Testing data loading...")
    print("="*60)
    
    tokenizer = load_tokenizer("NousResearch/Llama-2-7b-chat-hf")
    
    for ds in ['arc-c', 'obqa', 'boolq']:
        try:
            train_data, eval_data, preprocess_fn, num_choices = get_dataset_and_preprocess(
                ds, tokenizer, max_length=300
            )
            print(f"  {ds}: train={len(train_data)}, eval={len(eval_data)}, choices={num_choices}")
        except Exception as e:
            print(f"  {ds}: ERROR - {e}")
