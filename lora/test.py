import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


device = 'cuda'
checkpoint = 'HuggingFaceTB/SmolLM2-360M-Instruct'
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint).to(device)
model = PeftModel.from_pretrained(model,'./smollm2-python-lora')
model.eval()
prompt = """### Instruction:
Write a Python function to find the factorial of a number.
"""
inputs = tokenizer(prompt,return_tensors='pt').to(device)

with model.disable_adapter():
    with torch.no_grad():
        original_output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )

print('Original model:')
print(tokenizer.decode
      (original_output[0][inputs['input_ids'].shape[1]:],
       skip_special_tokens=True
))
with torch.no_grad():
    finetuned_output = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )
print('\nFine-Tuned Model:')
print(tokenizer.decode(
    finetuned_output[0][inputs['input_ids'].shape[1]:],
    skip_special_tokens=True
))