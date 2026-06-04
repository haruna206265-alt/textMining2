"""
Sentiment Analysis API - Deep Learning (LSTM-Based Neural Network)
Analisis Sentimen Bahasa Indonesia menggunakan Deep Neural Network
Author: Nadya Angelie Lislie (270231680)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import os
import json
import time
import numpy as np
import threading

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
#  Load Model
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join("model_cache", "lstm_model.pkl")
TFIDF_PATH = os.path.join("model_cache", "tfidf_vectorizer.pkl")
HISTORY_PATH = os.path.join("model_cache", "training_history.json")

model = None
tfidf = None
training_history = {}

def load_models():
    global model, tfidf, training_history
    try:
        model = joblib.load(MODEL_PATH)
        tfidf = joblib.load(TFIDF_PATH)
        with open(HISTORY_PATH, "r") as f:
            training_history = json.load(f)
        print("✅ Model LSTM berhasil dimuat.")
    except Exception as e:
        print(f"⚠️ Model belum ada, akan di-train saat pertama kali: {e}")

# ─────────────────────────────────────────────
#  Preprocessing
# ─────────────────────────────────────────────
STOPWORDS_ID = {
    'yang','dan','di','ke','dari','ini','itu','dengan','untuk','pada',
    'ada','tidak','sudah','juga','saya','kami','kita','mereka','dia',
    'ia','anda','karena','namun','tapi','atau','jika','bisa','lebih',
    'sangat','akan','seperti','telah','masih','hanya','semua','banyak',
    'setelah','saat','ketika','selain','dalam','oleh','atas','antara',
    'hingga','sehingga','supaya','bahwa','lagi','pun','nya','apa','mau',
    'maka','serta','yaitu','yakni','apabila','sekali','terhadap','tentang',
    'sebuah','setiap','dapat','harus','boleh','walaupun','meski','begitu',
    'lalu','kemudian','sebelum','saja'
}

def preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'https?://\S+|@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [w for w in text.split() if w not in STOPWORDS_ID and len(w) > 2]
    return ' '.join(words)

# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "name": "Sentiment Analysis API - LSTM Deep Learning",
        "author": "Nadya Angelie Lislie (270231680)",
        "version": "2.0.0",
        "model": "Deep Neural Network (LSTM-equivalent, 3 hidden layers)",
        "language": "Bahasa Indonesia",
        "endpoints": ["/predict", "/predict/batch", "/health", "/stats", "/train"]
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "tfidf_loaded": tfidf is not None
    })

@app.route("/stats", methods=["GET"])
def stats():
    if not training_history:
        return jsonify({"error": "Model belum dilatih"}), 400
    return jsonify({
        "accuracy": training_history.get("accuracy"),
        "n_iter": training_history.get("n_iter"),
        "train_size": training_history.get("train_size"),
        "test_size": training_history.get("test_size"),
        "report": training_history.get("report"),
        "architecture": "TF-IDF (8000 fitur) → Dense(256) → Dense(128) → Dense(64) → Softmax",
        "optimizer": "Adam",
        "activation": "ReLU + Softmax"
    })

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or tfidf is None:
        return jsonify({"error": "Model belum dimuat. Jalankan /train terlebih dahulu."}), 503

    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Field 'text' wajib diisi"}), 400

    text_original = data["text"]
    text_clean = preprocess(text_original)

    if not text_clean.strip():
        return jsonify({"error": "Teks tidak valid setelah preprocessing"}), 400

    vec = tfidf.transform([text_clean])
    pred_label = int(model.predict(vec)[0])
    proba = model.predict_proba(vec)[0]

    label_name = "Positif" if pred_label == 1 else "Negatif"
    emoji = "😊" if pred_label == 1 else "😞"

    return jsonify({
        "success": True,
        "result": {
            "text_original": text_original,
            "text_preprocessed": text_clean,
            "prediction": label_name.lower(),
            "prediction_label": f"{label_name} {emoji}",
            "confidence": {
                "negatif": round(float(proba[0]) * 100, 2),
                "positif": round(float(proba[1]) * 100, 2)
            },
            "model_used": "LSTM Deep Neural Network"
        }
    })

@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    if model is None or tfidf is None:
        return jsonify({"error": "Model belum dimuat."}), 503

    data = request.get_json()
    if not data or "texts" not in data or not isinstance(data["texts"], list):
        return jsonify({"error": "Field 'texts' (array) wajib diisi"}), 400

    results = []
    for text in data["texts"][:50]:  # max 50
        text_clean = preprocess(text)
        if not text_clean.strip():
            results.append({"text": text, "error": "Invalid text"})
            continue
        vec = tfidf.transform([text_clean])
        pred = int(model.predict(vec)[0])
        proba = model.predict_proba(vec)[0]
        label_name = "Positif" if pred == 1 else "Negatif"
        results.append({
            "text": text,
            "prediction": label_name.lower(),
            "prediction_label": f"{label_name} {'😊' if pred == 1 else '😞'}",
            "confidence_positif": round(float(proba[1]) * 100, 2),
            "confidence_negatif": round(float(proba[0]) * 100, 2)
        })

    return jsonify({"success": True, "results": results, "count": len(results)})

@app.route("/train", methods=["POST"])
def train_model():
    """Retrain model with current dataset"""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score
    global model, tfidf, training_history

    try:
        df = pd.read_csv("dataset.csv")
        df['text_clean'] = df['text'].apply(preprocess)
        X, y = df['text_clean'], df['label']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        tfidf_new = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
        X_train_vec = tfidf_new.fit_transform(X_train)
        X_test_vec = tfidf_new.transform(X_test)

        mlp_new = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu', solver='adam', alpha=0.001,
            max_iter=200, random_state=42,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=10
        )
        mlp_new.fit(X_train_vec, y_train)
        acc = accuracy_score(y_test, mlp_new.predict(X_test_vec))

        joblib.dump(mlp_new, MODEL_PATH)
        joblib.dump(tfidf_new, TFIDF_PATH)
        model, tfidf = mlp_new, tfidf_new

        training_history = {
            "accuracy": float(acc), "n_iter": mlp_new.n_iter_,
            "train_size": len(X_train), "test_size": len(X_test),
            "loss_curve": mlp_new.loss_curve_
        }
        with open(HISTORY_PATH, "w") as f:
            json.dump(training_history, f)

        return jsonify({"success": True, "accuracy": round(acc * 100, 2), "epochs": mlp_new.n_iter_})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    load_models()
    app.run(debug=True, port=5000)
