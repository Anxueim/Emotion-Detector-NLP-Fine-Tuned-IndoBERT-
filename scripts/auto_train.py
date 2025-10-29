import pandas as pd
import os
from scripts.train import train_model

def auto_retrain():
    new_data_path = "data/new_data/new_inputs.csv"
    train_path = "data/train_preprocess.csv"

    if os.path.exists(new_data_path):
        train_df = pd.read_csv(train_path)
        new_df = pd.read_csv(new_data_path)

        merged_df = pd.concat([train_df, new_df], ignore_index=True)
        merged_df.to_csv(train_path, index=False)

        print("New data merged — retraining model...")
        train_model()
        os.remove(new_data_path)
    else:
        print("No new data for retraining")

if __name__ == "__main__":
    auto_retrain()
