import os
import csv
from chatbot.inference import predict_emotion

DATA_PATH = "data/new_feedback.csv"

# Pastikan file ada
if not os.path.exists(DATA_PATH):
    with open(DATA_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])

def save_feedback(label, text):
    with open(DATA_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([label, text])
    print(f"Feedback tersimpan: ({label}) {text}")

def chatbot():
    print("Chatbot Emosi Deteksi (ketik 'exit' untuk keluar)\n")
    while True:
        text = input("Anda: ")
        if text.lower() == "exit":
            break
        emotion = predict_emotion(text)
        print(f"Prediksi emosi: {emotion}")
        
        # Simpan feedback
        feedback = input("Apakah prediksi sudah benar? (y/n): ")
        if feedback.lower() == "n":
            correct = input("Masukkan emosi yang benar marah/bosan/senang/takut/cinta/kangen/sedih (0/1/2/3/4/5/6): ")
            save_feedback(correct, text)

if __name__ == "__main__":
    chatbot()
