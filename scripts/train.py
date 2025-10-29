# scripts/train.py
import pandas as pd
from datasets import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments

# Load data
df = pd.read_csv(r"C:\Users\hp\OneDrive\Dokumen\Nlp\data\new_feedback.csv")  # sesuaikan path

# Buat dataset dari pandas DataFrame
dataset = Dataset.from_pandas(df)

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained("indobenchmark/indobert-base-p1")

# Tokenisasi
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

dataset = dataset.map(tokenize, batched=True)

# Rename kolom label dan set format ke PyTorch
dataset = dataset.rename_column("label", "labels")
dataset.set_format("torch")

# Load model
num_labels = len(df['label'].unique())
model = BertForSequenceClassification.from_pretrained(
    "indobenchmark/indobert-base-p1",
    num_labels=num_labels
)

# Training arguments
training_args = TrainingArguments(
    output_dir="model/",
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    save_total_limit=1,
    logging_dir="logs/",
    logging_steps=10,
    learning_rate=5e-5,
    # jangan pakai evaluation_strategy supaya kompatibel
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

# Train
trainer.train()

# Simpan model & tokenizer
model.save_pretrained("model/")
tokenizer.save_pretrained("model/")
print("Training selesai! Model & tokenizer tersimpan di folder 'model/'")
