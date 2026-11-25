import os
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1' 

import torch
from transformers import AutoTokenizer,AutoModelForCausalLM, Trainer, TrainingArguments
from transformers.utils import logging
logging.set_verbosity_error()
from peft import LoraConfig,TaskType, get_peft_model
from datasets import load_dataset


device = 'cuda'
checkpoint = 'HuggingFaceTB/SmolLM2-360M-Instruct'
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(checkpoint).to(device)
model.config.use_cache = False

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=['q_proj','v_proj'],
    task_type=TaskType.CAUSAL_LM
)
peft_model = get_peft_model(model,lora_config)

dataset = load_dataset('iamtarun/python_code_instructions_18k_alpaca')['train'].shuffle(seed=42).select(range(1000))
split = dataset.train_test_split(test_size=0.1,
                               seed=42)
train, eval_dtset = split['train'], split['test']

def format_example(data: dict) -> dict:
    instruction, in_put, output = data['instruction'], data['input'], data['output']

    prompt = f"""### Instruction:
{instruction}
"""

    if in_put:
        prompt += f"""### Input:
{in_put}"""

    completion = output 
    prompt_token = tokenizer(prompt,truncation=True,max_length=255)
    comp_token = tokenizer(completion,truncation=True,max_length=255)
    comp_token['input_ids'].append(tokenizer.eos_token_id)
    input_ids = prompt_token['input_ids'] + comp_token['input_ids']
    labels = [-100]*len(prompt_token['input_ids']) + comp_token['input_ids']
    attention_mask = [1]*len(input_ids)
    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attention_mask
    }

def collate_fn(string):
    input_ids = [item['input_ids'] for item in string]
    labels = [item['labels'] for item in string]
    attention_mask = [item['attention_mask'] for item in string]
    max_len = max(len(ids) for ids in input_ids)
    input_ids = [ids + [tokenizer.pad_token_id]*(max_len - len(ids)) for ids in input_ids]
    labels = [ids + [-100]*(max_len - len(ids)) for ids in labels]
    attention_mask = [ids + [0]*(max_len - len(ids)) for ids in attention_mask]
    return{
        'input_ids': torch.tensor(input_ids),
        'labels': torch.tensor(labels),
        'attention_mask': torch.tensor(attention_mask)
    }


train = train.map(format_example)
eval_dtset = eval_dtset.map(format_example)

train_args = TrainingArguments(
    output_dir='./lora-output',
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=2e-4,
    fp16=True,
    eval_strategy='epoch',
    save_strategy='no',
    report_to='none'
)
trainer = Trainer(
    model=peft_model,
    args=train_args,
    train_dataset=train,
    eval_dataset=eval_dtset,
    data_collator=collate_fn
)
trainer.train()
peft_model.save_pretrained('./smollm2-python-lora')
tokenizer.save_pretrained('./smollm2-python-lora')