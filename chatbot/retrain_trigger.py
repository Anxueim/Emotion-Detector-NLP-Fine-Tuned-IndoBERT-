import pandas as pd
import os
from datetime import datetime
import subprocess

def log_feedback(text, label):
    os.makedirs("data/new_data", exist_ok=True)
    df_path = "data/new_data/new_inputs.csv"

    new_entry = pd.DataFrame([[text, label]], columns=["text", "label"])

    if os.path.exists(df_path):
        df = pd.read_csv(df_path)
        df = pd.concat([df, new_entry], ignore_index=True)
    else:
        df = new_entry
    df.to_csv(df_path, index=False)

    # Jika data baru sudah banyak, retrain otomatis
    if len(df) >= 50:
        print("🔄 Auto retrain triggered!")
        subprocess.run(["python", "scripts/auto_train.py"])

