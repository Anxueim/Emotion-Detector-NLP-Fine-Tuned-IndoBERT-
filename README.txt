======Emotion Detector NLP (Fine-Tuned IndoBERT)======

Proyek ini adalah sistem deteksi emosi teks bahasa Indonesia menggunakan model BERT (indobenchmark/indobert-base-p1) yang di-fine-tune dengan dataset emosi buatan sendiri.
Mengenali 7 jenis emosi utama (Untuk saat ini):
0 = marah  
1 = bosan  
2 = senang  
3 = takut  
4 = cinta  
5 = kangen  
6 = sedih
7 jenis emosi utama ini bisa diganti sesuai kebutuhan atau ditambah atau diubah bahasanya

Struktur Folder
Nlp/
│
├── chatbot/
│   ├── __init__.py
│   ├── bot.py              # Menyimpan logika chatbot dan feedback
│   ├── inference.py        # Prediksi emosi (predict_emotion)
│   └── retrain_trigger.py  # Pemicu pelatihan ulang otomatis
│
├── data/
│   ├── train.csv                # Dataset utama (timestamp, label, text)
│   ├── new_feedback.csv         # Data umpan balik mentah
│   └── new_feedback_encoded.csv # Hasil encoding label feedback
│
├── model/
│   ├── config.json
│   ├── model.safetensors
│   ├── vocab.txt
│   └── checkpoint-*/           # Folder hasil pelatihan (checkpoints) dapat terisi sendiri
│
├── scripts/
│   ├── encode_labels.py        # Mengubah label teks jadi angka
│   ├── train.py                # Melatih model awal
│   ├── train_feedback.py       # Melatih ulang dari feedback
│   ├── evaluate.py             # Mengevaluasi model
│   └── auto_train.py           # Pelatihan otomatis dari feedback
│
├── retrain_from_feedback.py    # Skrip utama retrain otomatis
├── requirements.txt            # Dependensi Python
├── Main.py                     # Entry point opsional
└── README.txt                  # Dokumentasi proyek

Penggunaan pada terminal:
1. pip install -r requirements.txt       #instal Python 3.10+ dan lainnya
2. python scripts/train.py               #Pelatihan pertama
3. python scripts/evaluate.py            #Evaluasi model
4. python -m chatbot/bot.py              #Jalankan model jika hasil prediksi salah, sistem menyimpan teks ke data/new_feedback.csv agar bisa dipakai untuk pelatihan ulang.
5. python retrain_from_feedback.py       #Latih ulang dari feedback

EMOTION DETECTION WORKFLOW
───────────────────────────────────────────────

           +---------------------+
           |     User Input      |
           | "aku senang sekali" |
           +----------+----------+
                      |
                      v
          +-----------+------------+
          |  Tokenization (BERT)   |
          |  by AutoTokenizer      |
          +-----------+------------+
                      |
                      v
         +------------+-------------+
         |  Model Inference (BERT)  |
         |  predict_emotion()       |
         |  -> output: logits       |
         +------------+-------------+
                      |
                      v
         +------------+-------------+
         | Convert Logits to Label  |
         | Example: 2 = "senang"    |
         +------------+-------------+
                      |
                      v
      +---------------+---------------+
      | Display Result to User        |
      | "Prediksi: senang"            |
      +---------------+---------------+
                      |
                      v
  +-------------------+-------------------+
  | Feedback Collected if Wrong Prediction |
  | Saved to: data/new_feedback.csv        |
  +-------------------+-------------------+
                      |
                      v
     +----------------+----------------+
     | encode_labels.py                |
     | Convert feedback to numeric form|
     | → new_feedback_encoded.csv      |
     +----------------+----------------+
                      |
                      v
   +------------------+------------------+
   | retrain_from_feedback.py            |
   | Re-train model on new + old data    |
   | Save new weights in /model/checkpoint|
   +------------------+------------------+
                      |
                      v
            Model Updated for Better Accuracy
───────────────────────────────────────────────
untuk folder model bisa kunjungi drive dibawh
https://drive.google.com/drive/folders/1zO1cQDUFDJkMHfqVh0pT7dr-zM8zfL1D?usp=drive_link


