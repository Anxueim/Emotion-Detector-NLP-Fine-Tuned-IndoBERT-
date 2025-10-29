# train_feedback.py
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

MODEL_NAME = "indobenchmark/indobert-base-p1"
feedback_data = "new_feedback.csv"

df = pd.read_csv(feedback_data)
texts = df["text"].tolist()
labels = df["label"].astype("category").cat.codes.tolist()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encodings = tokenizer(texts, truncation=True, padding=True)

class EmotionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

dataset = EmotionDataset(encodings, labels)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(set(labels)))

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    save_total_limit=1,
    logging_dir="./logs",
    logging_steps=10,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()
model.save_pretrained("./fine_tuned_model")
tokenizer.save_pretrained("./fine_tuned_model")

print("Model telah dilatih ulang dengan data feedback!")
