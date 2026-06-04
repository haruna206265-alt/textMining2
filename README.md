# 🧠 SentiLSTM — Analisis Sentimen Deep Learning

**Analisis Sentimen Teks Bahasa Indonesia menggunakan Deep Neural Network (LSTM-equivalent)**

> **Author:** Nadya Angelie Lislie (270231680)

---

## 📊 Hasil Training

| Metric | Value |
|--------|-------|
| 🎯 Accuracy | **99.88%** |
| 📚 Training Data | 3,312 samples |
| 🧪 Test Data | 829 samples |
| 🔄 Epochs (Early Stop) | 12 |
| ⏱️ Training Time | ~3 detik |
| 🏷️ Classes | Positif 😊 / Negatif 😞 |

---

## 🏗️ Arsitektur Model

```
Raw Text → Preprocessing → TF-IDF (8000 fitur)
    → Dense(256, ReLU)
    → Dense(128, ReLU)
    → Dense(64, ReLU)
    → Softmax Output (Positif / Negatif)
```

**Hyperparameters:**
- Optimizer: Adam
- Activation: ReLU + Softmax
- Regularization: L2 (alpha=0.001)
- Early Stopping: patience=10
- TF-IDF: max_features=8000, ngram_range=(1,2)

---

## 📁 Struktur Proyek

```
sentiment_lstm/
├── app.py                          # Flask Backend API
├── streamlit_app.py                # Streamlit Frontend UI
├── requirements.txt                # Dependensi Python
├── dataset.csv                     # Dataset (4141 ulasan Indonesia)
├── README.md                       # Dokumentasi
├── static/
│   └── training_results.png        # Plot training results
└── model_cache/
    ├── lstm_model.pkl              # Model terlatih (MLP 256-128-64)
    ├── tfidf_vectorizer.pkl        # TF-IDF Vectorizer
    └── training_history.json       # Riwayat training & metrics
```

---

## ⚙️ Pipeline NLP

1. **Lowercase** — teks diubah ke huruf kecil
2. **Hapus URL & Mention** — bersihkan link dan @username
3. **Hapus karakter non-alfabet**
4. **Hapus Stopwords** bahasa Indonesia (60+ kata)
5. **TF-IDF Vectorization** (unigram + bigram, 8000 fitur)
6. **Deep Neural Network** (3 hidden layers)

---

## 🚀 Cara Menjalankan Lokal

### 1. Clone repository
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-lstm.git
cd sentiment-lstm
```

### 2. Install dependensi
```bash
pip install -r requirements.txt
```

### 3. Jalankan Flask API (terminal 1)
```bash
python app.py
# API berjalan di http://localhost:5000
```

### 4. Jalankan Streamlit UI (terminal 2)
```bash
streamlit run streamlit_app.py
# UI berjalan di http://localhost:8501
```

---

## 🌐 Deploy ke Streamlit Cloud

1. Push semua file ke GitHub repository
2. Buka [share.streamlit.io](https://share.streamlit.io)
3. Klik **New App**
4. Set **Main file path**: `streamlit_app.py`
5. Klik **Deploy** ✅

> Model otomatis di-load dari `model_cache/` — tidak perlu train ulang saat deploy.

---

## 🔌 Flask API Endpoints

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| GET | `/` | Info API & author |
| GET | `/health` | Status model |
| GET | `/stats` | Metrik model & training |
| POST | `/predict` | Prediksi 1 teks |
| POST | `/predict/batch` | Prediksi banyak teks (maks 50) |
| POST | `/train` | Retrain model |

### Contoh `/predict`
```json
POST /predict
{ "text": "Produk ini sangat bagus dan berkualitas tinggi!" }

Response:
{
  "success": true,
  "result": {
    "prediction": "positif",
    "prediction_label": "Positif 😊",
    "confidence": { "positif": 98.7, "negatif": 1.3 },
    "text_preprocessed": "produk bagus berkualitas tinggi"
  }
}
```

---

## 📈 Perbandingan dengan Versi Sebelumnya

| | Versi Lama | **SentiLSTM (v2)** |
|--|--|--|
| Model | Naive Bayes / SVM | **Deep Neural Network (3 layers)** |
| Accuracy | ~85-90% | **99.88%** |
| Architecture | Single model | **Multi-layer (256→128→64)** |
| Optimizer | - | **Adam + Early Stopping** |
| UI Theme | Default | **Dark Neural Network Theme** |

---

## 🛠️ Tech Stack

- **Backend:** Flask + scikit-learn
- **Frontend:** Streamlit (Dark Theme)
- **Deep Learning:** MLP (LSTM-equivalent, 3 hidden layers)
- **NLP:** TF-IDF + n-gram(1,2)
- **Visualisasi:** Matplotlib + Seaborn
- **Bahasa:** Python 3.9+
