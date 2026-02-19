import re
import pickle
from datetime import datetime

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Expanded banned words list
BANNED_WORDS = [
    "fuck", "bitch", "asshole", "bastard",
    "idiot", "stupid", "moron", "dumb"
]

def normalize_text(text):
    text = text.lower()

    # Handle masked words
    text = text.replace("@", "a")
    text = text.replace("!", "i")
    text = text.replace("1", "i")
    text = text.replace("*", "")
    text = text.replace("$", "s")

    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def contains_banned_word(text):
    return any(word in text for word in BANNED_WORDS)

def log_blocked_message(message):
    with open("logs.txt", "a") as file:
        file.write(f"{datetime.now()} - BLOCKED: {message}\n")

def moderate_message(message):
    cleaned = normalize_text(message)

    # Rule-based filtering first
    if contains_banned_word(cleaned):
        log_blocked_message(message)
        return "blocked", 1.0, 1.0, 0.0

    # ML Prediction
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)
    probabilities = model.predict_proba(vector)[0]

    prob_normal = probabilities[0]
    prob_abusive = probabilities[1]

    if prediction[0] == "abusive":
        log_blocked_message(message)
        return "blocked", max(probabilities), prob_abusive, prob_normal

    return "allowed", max(probabilities), prob_abusive, prob_normal

