from chatbot.bot import predict_emotion
import csv
import os
from datetime import datetime

print("Halo! Aku EmotionBot IndoBERT.")
print("Ketik 'keluar' untuk berhenti.\n")

feedback_file = "data/new_feedback.csv"

# Pastikan file CSV feedback sudah ada header-nya
if not os.path.exists(feedback_file):
    with open(feedback_file, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "label", "text"])  # header kolom

while True:
    text = input("Kamu: ")
    if text.lower() == "keluar":
        print(" Sampai jumpa!")
        break

    # Prediksi emosi dari model
    emotion = predict_emotion(text)
    print(f"Bot: Menurutku emosi kamu adalah  **{emotion}**")

    correct = input("Apakah prediksi ini benar? (y/n): ").strip().lower()
    if correct == "n":
        new_label = input("Masukkan emosi yang benar marah/bosan/senang/takut/cinta/kangen/sedih (0/1/2/3/4/5/6): ").strip().lower()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Simpan ke CSV feedback dengan timestamp
        with open(feedback_file, "a", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, new_label, text])

        print(f" [{timestamp}] Data '{text}' telah disimpan sebagai '{new_label}'.\n")

    elif correct == "y":
        print(" Oke, aku akan mengingat pola seperti itu!\n")
