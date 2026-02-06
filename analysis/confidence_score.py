import matplotlib.pyplot as plt
from load_model import model, tokenizer, clean_text, MAX_LEN
from test_data import texts
from tensorflow.keras.preprocessing.sequence import pad_sequences

cleaned = [clean_text(t) for t in texts]
seq = tokenizer.texts_to_sequences(cleaned)
padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

confidence = model.predict(padded)

plt.hist(confidence, bins=10)
plt.xlabel("Confidence Score")
plt.ylabel("Number of Samples")
plt.title("Confidence Score Distribution")
plt.savefig("confidence_score.png")
plt.show()
