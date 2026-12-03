import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from datasets import load_dataset



checkpoint = 'HuggingFaceTB/SmolLM2-360M-Instruct'
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    quantization_config=quantization_config,
    dtype=torch.float16,
    device_map='auto'
)

model = prepare_model_for_kbit_training(model)

config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias='none',
    target_modules=['q_proj','v_proj'],
    task_type='CAUSAL_LM'
)

lora_model = get_peft_model(model,config)

data = load_dataset('iamtarun/python_code_instructions_18k_alpaca')

dataset = data['train'].shuffle(seed=42).select(range(1000))
split = dataset.train_test_split(test_size=0.1,seed=42)
train_data = split['train']
test_data = split['test']

def format_data(example):
    instruction = example['instruction']
    in_put = example['input'] if example['input'] else ''
    user_input = instruction + '\n' + in_put
    output = example['output']
    messages = [
        {'role': 'user', 'content': user_input},
        {'role': 'assistant', 'content': output}
    ]
    prompt_str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    return {'text': prompt_str}

train_dtset = train_data.map(format_data)
test_dtset = test_data.map(format_data)


def tokenize_data(example):
    return tokenizer(
        example['text'],
        truncation=True,
        max_length=512
    )

train_token = train_dtset.map(tokenize_data)
test_token = test_dtset.map(tokenize_data)


train_token = train_token.select_columns(['input_ids','attention_mask'])
test_token = test_token.select_columns(['input_ids','attention_mask'])

def collator(features):
    batch = tokenizer.pad(features,return_tensors='pt')
    labels = batch['input_ids'].clone()
    labels[batch['attention_mask'] == 0] = -100
    batch['labels'] = labels
    return batch

train_args = TrainingArguments(
    output_dir='./qlora/results',
    num_train_epochs=4,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    eval_strategy='epoch',
    save_strategy='epoch',
    report_to='none',
    load_best_model_at_end=True
)
trainer = Trainer(
    model=lora_model,
    args=train_args,
    train_dataset=train_token,
    eval_dataset=test_token,
    data_collator=collator,
    processing_class=tokenizer
)

trainer.train(resume_from_checkpoint=True)
lora_model.save_pretrained('./smollm2-qlora-adapter')
tokenizer.save_pretrained('./smollm2-qlora-adapter')