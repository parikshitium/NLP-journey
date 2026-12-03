import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

checkpoint = 'HuggingFaceTB/SmolLM2-360M-Instruct'
adapter = './smollm2-qlora-adapter'

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    quantization_config=config,
    dtype=torch.float16,
    device_map='auto'
)
lora_model = PeftModel.from_pretrained(model,adapter)

model.eval()
lora_model.eval()

prompt = input("What's happening? ")

def generator(model,prompt):
    message = [
        {'role':'user','content': prompt}
    ]
    tokens = tokenizer.apply_chat_template(
        message,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors='pt'
    )
    ids = tokens['input_ids'].to(
        model.get_input_embeddings().weight.device
    )
    with torch.no_grad():
        response = model.generate(
            ids,
            max_new_tokens=150,
            do_sample=False
        )
        response = response[0][ids.shape[1]:]
    return tokenizer.decode(response,skip_special_tokens=True)

with lora_model.disable_adapter():
    normal = generator(lora_model,prompt)

lora = generator(lora_model,prompt)

print(f'Normal: {normal}')
print(f'LoRA: {lora}')