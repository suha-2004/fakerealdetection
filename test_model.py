import tensorflow as tf
import pickle
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 300
model = tf.keras.models.load_model("fake_news_model.keras")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text

samples = [
    "NASA discovered new exoplanet.",
    "Microsoft announced Windows 12 preview.",
    "Elon Musk buys Iceland."
]

for text in samples:
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    pred = model.predict(padded)[0][0]
    print(f"Text: {text}")
    print(f"Probability of Fake: {pred:.2f}")
    print(f"Result: {'Fake' if pred >= 0.5 else 'Real'}\n")
