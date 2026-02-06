import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

from load_model import model, tokenizer, clean_text, MAX_LEN
from test_data import texts, labels
from tensorflow.keras.preprocessing.sequence import pad_sequences

cleaned = [clean_text(t) for t in texts]
seq = tokenizer.texts_to_sequences(cleaned)
padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

pred = model.predict(padded)
pred_labels = (pred > 0.5).astype(int).flatten()

cm = confusion_matrix(labels, pred_labels)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()
