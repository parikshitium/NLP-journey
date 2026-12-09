import torch
from datasets import load_dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, TrainingArguments, Trainer
from transformers.utils import logging
logging.set_verbosity_error()
import numpy as np
import evaluate
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


data = load_dataset('falahmanalodi/Football-Commentary')['train']
data = data.class_encode_column('Type')

split = data.train_test_split(test_size=0.2,seed=42)
val_split = split['test'].train_test_split(test_size=0.5,seed=42)
train_dtset = split['train'].rename_column('Type','labels')
val_dtset = val_split['train'].rename_column('Type','labels')
test_dtset = val_split['test'].rename_column('Type','labels')

labels = data.features['Type'].names
id2label = {i: name for i, name in enumerate(labels)}
label2id = {name: i for i, name in enumerate(labels)}


checkpoint = 'distilbert-base-uncased'
tokenizer = DistilBertTokenizer.from_pretrained(checkpoint)

def tokenization(batch):
    return tokenizer(
        batch['Comment'],
        truncation=True,
        padding='max_length',
        max_length=128
    )
train_dtset = train_dtset.map(tokenization,batched=True)
val_dtset = val_dtset.map(tokenization,batched=True)
test_dtset = test_dtset.map(tokenization,batched=True)

train_data = train_dtset.select_columns(['input_ids','attention_mask','labels'])
val_data = val_dtset.select_columns(['input_ids','attention_mask','labels'])
test_data = test_dtset.select_columns(['input_ids','attention_mask','labels'])

model = DistilBertForSequenceClassification.from_pretrained(
    './results/checkpoint-1272',
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

acc_metric = evaluate.load('accuracy')
f1_metric = evaluate.load('f1')
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits,axis=-1)
    acc = acc_metric.compute(predictions=predictions,references=labels)['accuracy']
    f1 = f1_metric.compute(predictions=predictions,references=labels,average='macro')['f1']
    return {'accuracy': acc, 'f1': f1}

train_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=16,
    fp16=torch.cuda.is_available(),
    dataloader_pin_memory=True,
    dataloader_num_workers=0,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=0.1,
    optim='adamw_torch_fused',
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    save_total_limit=1,
    logging_steps=50,
    report_to=[]
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)
predictions = trainer.predict(test_data)
y_pred = np.argmax(predictions.predictions,axis=-1)
y_true = predictions.label_ids

cm = confusion_matrix(y_true,y_pred)
train_labels = np.array(train_data['labels'])
classes = np.unique(train_labels)
weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=train_labels
)
class_weights = torch.tensor(weights,dtype=torch.float)
class_weights = torch.clamp(class_weights,max=10)
class_weights = class_weights/class_weights.mean()
print(class_weights)