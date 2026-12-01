import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from transformers.utils import logging
logging.set_verbosity_error()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint = 'distilbert-base-uncased'

id2label = {
    0: 'NEGATIVE',
    1: 'POSITIVE'
}
label2id = {
    'NEGATIVE': 0,
    'POSITIVE': 1
}

model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels = 2,
    id2label=id2label,
    label2id=label2id
).to(device)
lora_model = PeftModel.from_pretrained(model,'sst2-lora')
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

text = input('Your statement: ')

text_token = tokenizer(
    text,
    return_tensors='pt',
    padding=True,
    truncation=True
).to(device)

lora_model.eval()
with torch.inference_mode():
    pred = lora_model(**text_token)
    prob = torch.argmax(pred.logits,dim=1)

sentiment = id2label[prob.item()]
print(f'Predicted Sentiment: {sentiment}')