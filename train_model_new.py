# ========================================
# FAKE NEWS DETECTION - IMPROVED TRAINING SCRIPT
# ========================================

import pandas as pd
import numpy as np
import re
import pickle
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from collections import Counter

# -----------------------------
# 1. LOAD DATASET WITH BALANCE CHECK
# -----------------------------
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 1   # Fake
true["label"] = 0   # Real

# Check for balance
print(f"Fake news samples: {len(fake)}")
print(f"Real news samples: {len(true)}")

# Balance the dataset if needed
min_samples = min(len(fake), len(true))
if len(fake) != len(true):
    print("Balancing dataset...")
    fake = fake.sample(min_samples, random_state=42)
    true = true.sample(min_samples, random_state=42)
    print(f"Balanced to {min_samples} samples each")

df = pd.concat([fake, true], ignore_index=True)
df = df[["text", "label"]]
df.dropna(inplace=True)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Total samples:", len(df))
print(df["label"].value_counts())

# -----------------------------
# 2. IMPROVED TEXT CLEANING
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    # Remove URLs
    text = re.sub(r"http\S+", "", text)
    # Keep punctuation that might be meaningful (exclamation marks, question marks)
    text = re.sub(r"[^a-z\s.!?]", "", text)
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["text"] = df["text"].apply(clean_text)

# -----------------------------
# 3. TRAIN / TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# -----------------------------
# 4. TOKENIZATION & PADDING
# -----------------------------
VOCAB_SIZE = 20000  # Reduced to avoid overfitting
MAX_LEN = 250       # Adjusted based on text length distribution

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_train),
    maxlen=MAX_LEN,
    padding="post"
)

X_test_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_test),
    maxlen=MAX_LEN,
    padding="post"
)

# -----------------------------
# 5. IMPROVED LSTM MODEL
# -----------------------------
model = Sequential([
    Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
    SpatialDropout1D(0.3),
    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(LSTM(64)),
    Dropout(0.5),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# 6. TRAIN MODEL WITH BETTER CALLBACKS
# -----------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=0.0001
)

checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

history = model.fit(
    X_train_seq,
    y_train,
    epochs=15,  # Increased epochs with early stopping
    batch_size=32,  # Smaller batch size for better generalization
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr, checkpoint]
)

# -----------------------------
# 7. EVALUATE MODEL WITH MORE METRICS
# -----------------------------
y_pred_prob = model.predict(X_test_seq)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nTEST RESULTS")
print(classification_report(y_test, y_pred, digits=4))

# Calculate precision, recall, F1 specifically for each class
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average=None)
print(f"Fake News (1): Precision={precision[1]:.4f}, Recall={recall[1]:.4f}, F1={f1[1]:.4f}")
print(f"Real News (0): Precision={precision[0]:.4f}, Recall={recall[0]:.4f}, F1={f1[0]:.4f}")

# -----------------------------
# 8. SAVE MODEL & TOKENIZER
# -----------------------------
model.save("fake_news_model.keras")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("✅ Training complete and files saved")