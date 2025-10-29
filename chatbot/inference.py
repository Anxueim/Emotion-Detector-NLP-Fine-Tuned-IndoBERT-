from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load tokenizer & model
MODEL_PATH = "model"
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

# Mapping label numerik ke teks
id2label = {
    0: "marah",
    1: "bosan",
    2: "senang",
    3: "takut",
    4: "cinta",
    5: "kangen",
    6: "sedih"
}

def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    prediction = torch.argmax(outputs.logits, dim=1).item()
    return id2label[prediction]
