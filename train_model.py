# ========================================
# FAKE NEWS DETECTION - TRAINING SCRIPT
# (WELFake = TRAIN, Fake+True = TEST)
# ========================================

import pandas as pd
import numpy as np
import re
import random
import pickle
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------
# 1. LOAD DATASETS
# -----------------------------
train_df = pd.read_csv("WELFake_Dataset.csv")   # TRAIN
fake = pd.read_csv("Fake.csv")                  # TEST
true = pd.read_csv("True.csv")                  # TEST

fake["label"] = 1
true["label"] = 0

test_df = pd.concat([fake, true], ignore_index=True)

# Ensure required columns
train_df = train_df[["text", "label"]]
test_df = test_df[["text", "label"]]

train_df.dropna(inplace=True)
test_df.dropna(inplace=True)

print("Training samples (WELFake):", len(train_df))
print("Test samples (Fake + True):", len(test_df))

# -----------------------------
# 2. CLEAN TEXT
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

train_df["text"] = train_df["text"].apply(clean_text)
test_df["text"] = test_df["text"].apply(clean_text)

# -----------------------------
# 3. DATA AUGMENTATION (NO NLPaug)
# -----------------------------
from nltk.corpus import wordnet
import nltk
nltk.download("wordnet")
nltk.download("omw-1.4")

def synonym_replacement(sentence, n=1):
    words = sentence.split()
    if len(words) < 2:
        return sentence

    new_words = words.copy()
    random_word_list = list(set(words))
    random.shuffle(random_word_list)

    num_replaced = 0
    for word in random_word_list:
        synonyms = wordnet.synsets(word)
        if synonyms:
            syns = [l.name() for s in synonyms for l in s.lemmas() if l.name() != word]
            if syns:
                new_words = [syns[0] if w == word else w for w in new_words]
                num_replaced += 1
        if num_replaced >= n:
            break

    return " ".join(new_words)

# Apply augmentation to PART of training data
augmented_texts = [
    synonym_replacement(text, n=1)
    for text in train_df["text"].sample(frac=0.5, random_state=42)
]

augmented_df = pd.DataFrame({
    "text": augmented_texts,
    "label": train_df["label"].sample(frac=0.5, random_state=42).values
})

train_df = pd.concat([train_df, augmented_df], ignore_index=True)
train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Training samples after augmentation:", len(train_df))

# -----------------------------
# 4. TOKENIZATION & PADDING
# -----------------------------
VOCAB_SIZE = 30000
MAX_LEN = 300

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(train_df["text"])

X = pad_sequences(
    tokenizer.texts_to_sequences(train_df["text"]),
    maxlen=MAX_LEN,
    padding="post"
)
y = train_df["label"].values

X_test = pad_sequences(
    tokenizer.texts_to_sequences(test_df["text"]),
    maxlen=MAX_LEN,
    padding="post"
)
y_test = test_df["label"].values

# -----------------------------
# 5. TRAIN / VALIDATION SPLIT
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 6. BUILD MODEL
# -----------------------------
model = Sequential([
    Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(LSTM(32)),
    Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# 7. TRAIN
# -----------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

model.fit(
    X_train, y_train,
    epochs=8,
    batch_size=64,
    validation_data=(X_val, y_val),
    callbacks=[early_stop]
)

# -----------------------------
# 8. EVALUATE
# -----------------------------
y_pred = (model.predict(X_test) > 0.5).astype(int)

print("\nTEST RESULTS:")
print(classification_report(y_test, y_pred, digits=4))

# -----------------------------
# 9. SAVE
# -----------------------------
model.save("fake_news_model.keras")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("✅ Training complete")
