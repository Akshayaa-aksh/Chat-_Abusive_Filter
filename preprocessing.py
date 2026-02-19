import pandas as pd
import re
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')

df = pd.read_csv("chat_dataset.csv")

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()   # ← simple tokenization
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(preprocess)

df.to_csv("cleaned_dataset.csv", index=False)

print("Preprocessing complete!")

