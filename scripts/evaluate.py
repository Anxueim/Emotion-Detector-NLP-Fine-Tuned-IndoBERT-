from transformers import BertForSequenceClassification, BertTokenizer
import pandas as pd
import torch
from sklearn.metrics import classification_report

model_path = "model/"
tokenizer = BertTokenizer.from_pretrained(model_path + "tokenizer/")
model = BertForSequenceClassification.from_pretrained(model_path)

test_df = pd.read_csv("data/test_preprocess.csv")

texts = test_df["text"].tolist()
labels = test_df["label"].tolist()

label_names = list(set(labels))
label2id = {label: i for i, label in enumerate(label_names)}
id2label = {i: label for label, i in label2id.items()}

preds, trues = [], []
for text, label in zip(texts, labels):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    outputs = model(**inputs)
    pred = torch.argmax(outputs.logits, dim=1).item()
    preds.append(id2label[pred])
    trues.append(label)

print(classification_report(trues, preds))
