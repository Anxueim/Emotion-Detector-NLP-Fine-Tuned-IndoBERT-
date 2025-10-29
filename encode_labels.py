import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load CSV asli
df = pd.read_csv(r"C:\Users\hp\OneDrive\Dokumen\Nlp\data\new_feedback.csv")

# Encode label string menjadi integer
le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])

# Simpan CSV baru
df.to_csv(r"C:\Users\hp\OneDrive\Dokumen\Nlp\data\new_feedback_encoded.csv", index=False)

print("CSV berhasil disimpan!")
