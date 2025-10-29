# retrain_from_feedback.py
import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# 1️⃣ Load data feedback
print("📚 Memuat data feedback...")
df = pd.read_csv(r"C:\Users\hp\OneDrive\Dokumen\Nlp\data\new_feedback_encoded.csv")

# Hapus baris dengan teks kosong
df = df.dropna(subset=['text'])

# Pastikan label tipe Long
df['label'] = df['label'].astype(int)

# 2️⃣ Convert ke Dataset Hugging Face
dataset = Dataset.from_pandas(df)

# 3️⃣ Load tokenizer dan model
print("⚙️ Memuat model...")
tokenizer = BertTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
model = BertForSequenceClassification.from_pretrained(
    "indobenchmark/indobert-base-p1", 
    num_labels=len(df['label'].unique())
)

# 4️⃣ Tokenize dataset
def tokenize_and_cast(batch):
    tokenized = tokenizer(
        batch['text'],
        padding="max_length",    # semua sequence sama panjang
        truncation=True,
        max_length=128           # bisa diubah sesuai kebutuhan
    )
    tokenized['labels'] = torch.tensor(batch['label'], dtype=torch.long)
    return tokenized

dataset = dataset.map(tokenize_and_cast, batched=True)

# 5️⃣ Split train & eval (misal 90% train, 10% eval)
dataset = dataset.train_test_split(test_size=0.1)

# 6️⃣ TrainingArguments
training_args = TrainingArguments(
    output_dir="model/",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="logs/",
    logging_steps=10,
    learning_rate=5e-5,
    save_total_limit=2
)

# 7️⃣ Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['test'],
    tokenizer=tokenizer
)

# 8️⃣ Train
print("🚀 Melatih ulang model dengan feedback...")
trainer.train()

# 9️⃣ Simpan model & tokenizer
print("✅ Training selesai! Model & tokenizer tersimpan di folder 'model/'")
model.save_pretrained("model/")
tokenizer.save_pretrained("model/")
