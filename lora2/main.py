import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
import os
from transformers.utils import logging
logging.set_verbosity_error()


device = 'cuda' if torch.cuda.is_available() else 'cpu'

id2label = {
    0: 'NEGATIVE',
    1: 'POSITIVE'
}
label2id = {
    'NEGATIVE': 0,
    'POSITIVE': 1
}

checkpoint = 'distilbert-base-uncased'
model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=len(id2label),
    id2label=id2label,
    label2id=label2id
).to(device)

tokenizer = AutoTokenizer.from_pretrained(checkpoint)

data = load_dataset('stanfordnlp/sst2')
train = data['train'].select(range(3000))
valid = data['validation']

train_sentence = list(train['sentence'])
val_sentence = list(valid['sentence'])

train_token = tokenizer(
    train_sentence,
    padding=True,
    truncation=True,
    return_tensors='pt'
).to(device)
val_token = tokenizer(
    val_sentence,
    padding=True,
    truncation=True,
    return_tensors='pt'
).to(device)
train_label = torch.tensor(train['label']).to(device)
val_label = torch.tensor(valid['label']).to(device)

config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=['q_lin','v_lin'],
    task_type='SEQ_CLS',
    modules_to_save=['pre_classifier','classifier']
)
lora_model = get_peft_model(model,config)

train_dtset = TensorDataset(train_token['input_ids'],train_token['attention_mask'],train_label)
val_dtset = TensorDataset(val_token['input_ids'],val_token['attention_mask'],val_label)

train_dtload = DataLoader(
    train_dtset,
    batch_size=16,
    shuffle=True
)
val_dtload = DataLoader(
    val_dtset,
    batch_size=16,
    shuffle=False
)
optimizer = AdamW(
    lora_model.parameters(),
    lr=2e-4
)

for epoch in range(3):
    train_loss = 0
    for ids, mask, labels in train_dtload:
        pred = lora_model(input_ids=ids,
                          attention_mask=mask,
                          labels=labels)
        loss = pred.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        train_loss += loss.item()
    total_loss = train_loss/len(train_dtload)

lora_model.eval()
all_preds = []
all_labels = []
val_loss = 0
with torch.no_grad():
    for ids, mask, labels in val_dtload:
        prob = lora_model(input_ids=ids,
                        attention_mask=mask,
                        labels=labels)
        loss = prob.loss
        preds = torch.argmax(prob.logits,dim=1)
        val_loss += loss.item()
        all_preds.append(preds)
        all_labels.append(labels)
    val_loss = val_loss/len(val_dtload)
    all_preds = torch.cat(all_preds,dim=0)
    all_labels = torch.cat(all_labels,dim=0)

acc = (all_preds == all_labels).float().mean().item( )

os.makedirs('sst2-lora',exist_ok=True)
lora_model.save_pretrained('sst2-lora')
tokenizer.save_pretrained('sst2-lora')