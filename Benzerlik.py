import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import pickle

CSV_PATH = r"C:\Users\yusuf\PycharmProjects\TF proje\egitim_verisi.csv"

print("CSV yükleniyor...")
df = pd.read_csv(CSV_PATH)

# CSV kolonlarını ayarla
INPUT_COL = "text"
TARGET_COL = "summary"

df = df[[INPUT_COL, TARGET_COL]].dropna()

print("Toplam makale:", len(df))

print("Embedding modeli yükleniyor...")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

print("Embedding hesaplanıyor...")
embeddings = model.encode(df[INPUT_COL].tolist(), convert_to_tensor=True)

data = {
    "texts": df[INPUT_COL].tolist(),
    "summaries": df[TARGET_COL].tolist(),
    "embeddings": embeddings
}

with open("benzerlik_embeddings.pkl", "wb") as f:
    pickle.dump(data, f)

print("Hazır! benzerlik_embeddings.pkl oluşturuldu.")
