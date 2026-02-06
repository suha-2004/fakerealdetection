from flask import Flask, render_template, request, redirect, url_for, session
import tensorflow as tf
import pickle
import re
import numpy as np  # Import numpy for any potential array operations
from tensorflow.keras.preprocessing.sequence import pad_sequences
from datetime import datetime

# ======================
# APP CONFIG
# ======================
app = Flask(__name__)
app.secret_key = "super_secret_key_change_later" # IMPORTANT: Change this in production

# --- IMPORTANT: These MUST match your training script ---
MAX_LEN = 250  # Must match the maxlen used in pad_sequences during training
MIN_WORDS = 20  # Minimum words required for a prediction

# ======================
# LOAD MODEL & TOKENIZER
# ======================
try:
    model = tf.keras.models.load_model("fake_news_model.keras")
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    # Handle the error appropriately, maybe exit or use a dummy model
    model = None

try:
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    print("✅ Tokenizer loaded successfully.")
except Exception as e:
    print(f"❌ Error loading tokenizer: {e}")
    # Handle the error
    tokenizer = None


# ======================
# TEMP USER STORE (DEMO)
# ======================
# In a real app, use a database like SQLite, PostgreSQL, etc.
users = {}

# ======================
# TEXT CLEANING (Must match training script)
# ======================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    # Keep punctuation that might be meaningful (exclamation marks, question marks)
    text = re.sub(r"[^a-z\s.!?]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ======================
# ROUTES
# ======================
@app.route("/")
def index():
    return render_template("index.html")

# ----------------------
# LOGIN / SIGNUP
# ----------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()

        # SIGNUP LOGIC
        if "signup" in request.form:
            if not username or not password:
                return render_template("login.html", error="Fill all fields")
            if username in users:
                return render_template("login.html", error="User already exists")
            users[username] = password
            session[username + "_history"] = []
            return redirect(url_for("login"))

        # LOGIN LOGIC
        if users.get(username) == password:
            session["user"] = username
            session.setdefault(username + "_history", [])
            return redirect(url_for("dashboard"))

        return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")

# ----------------------
# DASHBOARD
# ----------------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    history = session.get(session["user"] + "_history", [])
    return render_template("dashboard.html", history=history[-5:])

# ----------------------
# DETECT NEWS (MAIN LOGIC)
# ----------------------
@app.route("/detect", methods=["GET", "POST"])
def detect():
    if "user" not in session:
        return redirect(url_for("login"))

    result = None
    confidence = None
    warning = None
    fake_prob_percent = None
    real_prob_percent = None

    if request.method == "POST":
        text = request.form.get("news", "")

        # --- Input Validation ---
        if not text.strip():
            warning = "Please enter news content."
            return render_template("detect.html", warning=warning)

        if len(text.split()) < MIN_WORDS:
            warning = f"Please enter at least {MIN_WORDS} words for a more accurate prediction."
            return render_template("detect.html", warning=warning, text=text)

        # --- Preprocessing ---
        cleaned = clean_text(text)
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

        # --- Prediction ---
        if model and tokenizer:
            # Get the raw prediction from the model
            raw_pred = model.predict(padded, verbose=0)[0][0]
            
            # --- DEBUGGING: Print to your console ---
            print(f"\n--- New Prediction ---")
            print(f"Text: {text[:100]}...")
            print(f"Raw Model Output: {raw_pred}")

            # The model output is the probability of being FAKE (label 1)
            fake_prob = float(raw_pred)
            real_prob = 1 - fake_prob
            
            # Convert to percentages for display
            fake_prob_percent = round(fake_prob * 100, 2)
            real_prob_percent = round(real_prob * 100, 2)
            
            # Calculate overall confidence
            confidence = round(max(fake_prob, real_prob) * 100, 2)
            
            print(f"Fake Probability: {fake_prob_percent}%")
            print(f"Real Probability: {real_prob_percent}%")
            print(f"Confidence: {confidence}%")
            print("----------------------\n")

            # --- IMPROVED DECISION LOGIC ---
            # The threshold is now 0.5. We always make a decision.
            # The confidence level determines if we say "News" or "Likely News".
            if real_prob > fake_prob:  # More likely to be Real
                if real_prob >= 0.75:
                    result = "Real News ✅"
                else:
                    result = f"Likely Real News ⚠️ ({real_prob_percent}% confidence)"
            else:  # More likely to be Fake
                if fake_prob >= 0.75:
                    result = "Fake News ❌"
                else:
                    result = f"Likely Fake News ⚠️ ({fake_prob_percent}% confidence)"

            # --- Save to History ---
            key = session["user"] + "_history"
            history = session.get(key, [])
            history.append({
                "text": text[:150] + ("..." if len(text) > 150 else ""),
                "result": result,
                "confidence": confidence,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M")
            })
            session[key] = history
        else:
            warning = "Model or Tokenizer not loaded. Cannot make a prediction."

    return render_template(
        "detect.html",
        result=result,
        confidence=confidence,
        warning=warning,
        fake_prob=fake_prob_percent,
        real_prob=real_prob_percent
    )

# ----------------------
# HISTORY
# ----------------------
@app.route("/history")
def view_history():
    if "user" not in session:
        return redirect(url_for("login"))

    history = session.get(session["user"] + "_history", [])
    return render_template("history.html", history=history)

# ----------------------
# PROFILE
# ----------------------
@app.route("/profile")
def profile():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("profile.html", user=session["user"])

# ----------------------
# LOGOUT
# ----------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

# ======================
# RUN APP
# ======================
if __name__ == "__main__":
    app.run(debug=True)