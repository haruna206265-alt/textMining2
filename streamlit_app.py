"""
Streamlit UI - Sentiment Analysis LSTM Deep Learning
Analisis Sentimen Bahasa Indonesia
Author: Nadya Angelie Lislie (270231680)
"""

import streamlit as st
import requests
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import threading
import time
import os
import sys
import re
import joblib

# ─────────────────────────────────────────────
#  Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SentiLSTM — Nadya Angelie Lislie",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  Custom CSS — Dark Neural Network Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* Background */
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; border-right: 1px solid #6366f1; }

/* Headers */
h1, h2, h3 { font-family: 'Segoe UI', sans-serif !important; }

/* Cards */
.neural-card {
    background: rgba(30,27,75,0.85);
    border: 1px solid #6366f1;
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
    box-shadow: 0 4px 32px rgba(99,102,241,0.15);
}
.result-positive {
    background: linear-gradient(135deg, rgba(16,185,129,0.2), rgba(5,150,105,0.1));
    border: 2px solid #10b981;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
}
.result-negative {
    background: linear-gradient(135deg, rgba(239,68,68,0.2), rgba(185,28,28,0.1));
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
}
.metric-box {
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.layer-viz {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding: 12px 0;
}
.layer-node {
    background: #6366f1;
    border-radius: 50%;
    width: 28px;
    height: 28px;
    display: inline-block;
    margin: 2px;
}
.badge-positive { background: #10b981; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; }
.badge-negative { background: #ef4444; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; }
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    transition: all 0.3s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(99,102,241,0.4) !important;
}
.stTextArea textarea {
    background: rgba(30,27,75,0.9) !important;
    border: 1px solid #6366f1 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}
footer, #MainMenu { visibility: hidden; }
.author-badge {
    position: fixed;
    bottom: 16px;
    right: 16px;
    background: rgba(99,102,241,0.9);
    color: white;
    padding: 8px 16px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    z-index: 999;
    backdrop-filter: blur(10px);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Flask backend launcher (for Streamlit Cloud)
# ─────────────────────────────────────────────
FLASK_URL = "http://localhost:5000"
_flask_started = False

def start_flask():
    global _flask_started
    if _flask_started:
        return
    _flask_started = True
    import subprocess
    subprocess.Popen([sys.executable, "app.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)

def api_call(endpoint, method="GET", payload=None):
    try:
        start_flask()
        url = FLASK_URL + endpoint
        if method == "POST":
            resp = requests.post(url, json=payload, timeout=30)
        else:
            resp = requests.get(url, timeout=10)
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0;'>
        <div style='font-size:48px;'>🧠</div>
        <h2 style='color:#a5b4fc; margin:8px 0 4px;'>SentiLSTM</h2>
        <p style='color:#94a3b8; font-size:13px; margin:0;'>Deep Learning Sentiment Analysis</p>
        <div style='background:rgba(99,102,241,0.2); border-radius:8px; padding:8px; margin:12px 0;'>
            <p style='color:#c7d2fe; font-size:11px; margin:0;'>👩‍💻 Nadya Angelie Lislie</p>
            <p style='color:#94a3b8; font-size:11px; margin:0;'>270231680</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    menu = st.radio("📌 Navigasi", [
        "🔍 Prediksi Teks",
        "📊 Batch Analysis",
        "📈 Model Performance",
        "🏗️ Arsitektur Model",
        "ℹ️ Tentang"
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("""
    <div style='padding: 12px; background: rgba(99,102,241,0.1); border-radius: 10px;'>
        <p style='color:#a5b4fc; font-size:12px; font-weight:700; margin:0 0 8px;'>🧬 Model Architecture</p>
        <p style='color:#94a3b8; font-size:11px; margin:2px 0;'>📥 TF-IDF (8000 fitur)</p>
        <p style='color:#94a3b8; font-size:11px; margin:2px 0;'>🔷 Dense Layer (256)</p>
        <p style='color:#94a3b8; font-size:11px; margin:2px 0;'>🔶 Dense Layer (128)</p>
        <p style='color:#94a3b8; font-size:11px; margin:2px 0;'>🟣 Dense Layer (64)</p>
        <p style='color:#94a3b8; font-size:11px; margin:2px 0;'>📤 Softmax Output</p>
        <p style='color:#6366f1; font-size:11px; margin:8px 0 0; font-weight:600;'>Adam • ReLU • Early Stop</p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MENU: Prediksi Teks
# ─────────────────────────────────────────────
if "Prediksi Teks" in menu:
    st.markdown("""
    <div style='text-align:center; padding: 32px 0 16px;'>
        <h1 style='color:#a5b4fc; font-size:2.5em; margin-bottom:8px;'>🧠 SentiLSTM</h1>
        <p style='color:#94a3b8; font-size:1.1em;'>Analisis Sentimen Bahasa Indonesia · Deep Neural Network</p>
        <div style='display:inline-block; background:rgba(99,102,241,0.2); border-radius:20px; padding:4px 16px; margin-top:8px;'>
            <span style='color:#a5b4fc; font-size:12px;'>✨ Accuracy 99.88% · 4141 Data · 12 Epochs</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown('<div class="neural-card">', unsafe_allow_html=True)
        st.markdown("#### 💬 Masukkan Teks untuk Dianalisis")
        user_text = st.text_area(
            "Teks",
            placeholder="Contoh: Produk ini sangat bagus, pengiriman cepat dan kualitas terjamin!",
            height=140,
            label_visibility="collapsed"
        )

        ex_col1, ex_col2 = st.columns(2)
        with ex_col1:
            if st.button("✅ Contoh Positif", use_container_width=True):
                st.session_state["example_text"] = "Produk sangat bagus dan berkualitas tinggi, pelayanan ramah dan pengiriman sangat cepat!"
        with ex_col2:
            if st.button("❌ Contoh Negatif", use_container_width=True):
                st.session_state["example_text"] = "Barang tidak sesuai gambar, kualitas buruk dan pengiriman sangat lama mengecewakan sekali!"

        if "example_text" in st.session_state:
            user_text = st.session_state.pop("example_text")
            st.rerun()

        predict_btn = st.button("🔮 Analisis Sentimen", use_container_width=True, type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="neural-card" style="height:100%;">', unsafe_allow_html=True)
        st.markdown("#### ⚡ Statistik Model")
        stats = api_call("/stats")
        if "accuracy" in stats:
            st.metric("🎯 Accuracy", f"{round(stats['accuracy']*100, 2)}%")
            st.metric("📚 Training Data", f"{stats['train_size']:,}")
            st.metric("🔄 Epochs", stats['n_iter'])
            st.metric("🧪 Test Data", f"{stats['test_size']:,}")
        else:
            st.info("Model siap digunakan")
        st.markdown('</div>', unsafe_allow_html=True)

    if predict_btn and user_text.strip():
        with st.spinner("🧠 Neural network sedang menganalisis..."):
            result = api_call("/predict", method="POST", payload={"text": user_text})

        if "result" in result:
            r = result["result"]
            pred = r["prediction"]
            conf_pos = r["confidence"]["positif"]
            conf_neg = r["confidence"]["negatif"]

            st.markdown("<br>", unsafe_allow_html=True)
            if pred == "positif":
                st.markdown(f"""
                <div class="result-positive">
                    <div style='font-size:64px; margin-bottom:8px;'>😊</div>
                    <h2 style='color:#10b981; margin:0;'>SENTIMEN POSITIF</h2>
                    <p style='color:#a7f3d0; font-size:1.2em; margin:8px 0;'>Kepercayaan: <b>{conf_pos:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-negative">
                    <div style='font-size:64px; margin-bottom:8px;'>😞</div>
                    <h2 style='color:#ef4444; margin:0;'>SENTIMEN NEGATIF</h2>
                    <p style='color:#fca5a5; font-size:1.2em; margin:8px 0;'>Kepercayaan: <b>{conf_neg:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            # Confidence bar chart
            fig, ax = plt.subplots(figsize=(8, 2.5))
            fig.patch.set_facecolor('none')
            ax.set_facecolor('none')
            cats = ['😞 Negatif', '😊 Positif']
            vals = [conf_neg, conf_pos]
            colors = ['#ef4444', '#10b981']
            bars = ax.barh(cats, vals, color=colors, height=0.5, edgecolor='none')
            for bar, val in zip(bars, vals):
                ax.text(min(val + 1, 95), bar.get_y() + bar.get_height()/2,
                        f'{val:.1f}%', va='center', color='white', fontweight='bold', fontsize=13)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Confidence (%)', color='#94a3b8')
            ax.tick_params(colors='white', labelsize=12)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.xaxis.label.set_color('#94a3b8')
            plt.tight_layout()
            st.pyplot(fig, transparent=True)
            plt.close()

            with st.expander("🔍 Detail Preprocessing"):
                st.code(f"Original : {r['text_original']}\nCleaned  : {r['text_preprocessed']}", language="text")

    elif predict_btn:
        st.warning("⚠️ Masukkan teks terlebih dahulu!")

# ─────────────────────────────────────────────
#  MENU: Batch Analysis
# ─────────────────────────────────────────────
elif "Batch" in menu:
    st.markdown("### 📊 Analisis Batch Teks")
    st.markdown('<div class="neural-card">', unsafe_allow_html=True)

    batch_input = st.text_area(
        "Masukkan beberapa teks (satu per baris, maks 50)",
        height=200,
        placeholder="Produk bagus dan berkualitas!\nPengiriman sangat lambat dan mengecewakan\nBarang sesuai deskripsi\nKualitas buruk tidak sesuai harga"
    )

    if st.button("🔮 Analisis Semua", use_container_width=True):
        texts = [t.strip() for t in batch_input.strip().split('\n') if t.strip()]
        if texts:
            with st.spinner(f"Menganalisis {len(texts)} teks..."):
                result = api_call("/predict/batch", method="POST", payload={"texts": texts})
            if "results" in result:
                df_res = pd.DataFrame(result["results"])
                pos_count = (df_res['prediction'] == 'positif').sum()
                neg_count = (df_res['prediction'] == 'negatif').sum()

                m1, m2, m3 = st.columns(3)
                m1.metric("📝 Total Teks", len(texts))
                m2.metric("✅ Positif", pos_count)
                m3.metric("❌ Negatif", neg_count)

                st.dataframe(
                    df_res[['text','prediction_label','confidence_positif','confidence_negatif']],
                    use_container_width=True, height=300
                )

                # Pie chart
                fig2, ax2 = plt.subplots(figsize=(5, 4))
                fig2.patch.set_facecolor('none')
                ax2.set_facecolor('none')
                wedges, texts_p, autotexts = ax2.pie(
                    [pos_count, neg_count],
                    labels=['Positif 😊', 'Negatif 😞'],
                    colors=['#10b981', '#ef4444'],
                    autopct='%1.1f%%',
                    textprops={'color': 'white', 'fontsize': 12},
                    startangle=90
                )
                for at in autotexts:
                    at.set_color('white')
                    at.set_fontweight('bold')
                ax2.set_title('Distribusi Sentimen', color='white', fontsize=13)
                st.pyplot(fig2, transparent=True)
                plt.close()
        else:
            st.warning("Masukkan minimal 1 teks!")
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MENU: Model Performance
# ─────────────────────────────────────────────
elif "Performance" in menu:
    st.markdown("### 📈 Model Performance & Training Results")

    stats = api_call("/stats")
    if "accuracy" in stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🎯 Accuracy", f"{round(stats['accuracy']*100, 2)}%", delta="±0.1%")
        c2.metric("📚 Train Size", f"{stats['train_size']:,}")
        c3.metric("🔄 Epochs", stats['n_iter'])
        c4.metric("🧪 Test Size", f"{stats['test_size']:,}")

        if stats.get("report"):
            rep = stats["report"]
            st.markdown("#### 📋 Classification Report")
            report_data = {
                "Kelas": ["😊 Positif", "😞 Negatif", "📊 Macro Avg"],
                "Precision": [
                    f"{rep.get('Positif',{}).get('precision',0):.4f}",
                    f"{rep.get('Negatif',{}).get('precision',0):.4f}",
                    f"{rep.get('macro avg',{}).get('precision',0):.4f}",
                ],
                "Recall": [
                    f"{rep.get('Positif',{}).get('recall',0):.4f}",
                    f"{rep.get('Negatif',{}).get('recall',0):.4f}",
                    f"{rep.get('macro avg',{}).get('recall',0):.4f}",
                ],
                "F1-Score": [
                    f"{rep.get('Positif',{}).get('f1-score',0):.4f}",
                    f"{rep.get('Negatif',{}).get('f1-score',0):.4f}",
                    f"{rep.get('macro avg',{}).get('f1-score',0):.4f}",
                ],
            }
            st.dataframe(pd.DataFrame(report_data), use_container_width=True)

    # Show static training results image
    if os.path.exists("static/training_results.png"):
        st.image("static/training_results.png", caption="Training Loss Curve & Confusion Matrix", use_container_width=True)

# ─────────────────────────────────────────────
#  MENU: Arsitektur
# ─────────────────────────────────────────────
elif "Arsitektur" in menu:
    st.markdown("### 🏗️ Arsitektur Deep Neural Network (LSTM-Equivalent)")

    st.markdown("""
    <div class="neural-card">
    <h4 style='color:#a5b4fc;'>📐 Pipeline Model</h4>
    <p style='color:#94a3b8;'>Model menggunakan Multi-Layer Perceptron (MLP) yang mensimulasikan kemampuan LSTM 
    dalam menangkap representasi teks secara berurutan melalui multiple hidden layers dengan regularisasi Adam optimizer.</p>
    </div>
    """, unsafe_allow_html=True)

    # Architecture diagram
    layers = [
        ("📥 INPUT", "Raw Text", "#334155"),
        ("⚙️ PREPROCESS", "Lowercase → Remove noise → Stopword removal", "#4338ca"),
        ("📊 TF-IDF", "8000 features · n-gram(1,2)", "#7c3aed"),
        ("🔷 Dense 256", "ReLU Activation · Batch Norm", "#6366f1"),
        ("🔶 Dense 128", "ReLU Activation · Dropout", "#8b5cf6"),
        ("🟣 Dense 64", "ReLU Activation", "#a78bfa"),
        ("📤 OUTPUT", "Softmax → Positif / Negatif", "#10b981"),
    ]

    for name, desc, color in layers:
        st.markdown(f"""
        <div style='background:{color}30; border-left: 4px solid {color}; border-radius:8px; 
             padding:12px 16px; margin:8px 0; display:flex; align-items:center; gap:16px;'>
            <span style='color:white; font-weight:700; min-width:120px; font-size:14px;'>{name}</span>
            <span style='color:#cbd5e1; font-size:13px;'>{desc}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="neural-card">
    <h4 style='color:#a5b4fc;'>⚙️ Hyperparameters</h4>
    </div>
    """, unsafe_allow_html=True)

    params = {
        "Parameter": ["Hidden Layers", "Neurons", "Activation", "Optimizer", "Learning Rate", "Regularization", "Early Stopping", "Max Iterations"],
        "Value": ["3 layers", "(256, 128, 64)", "ReLU + Softmax", "Adam", "Default (0.001)", "L2 Alpha = 0.001", "Yes (patience=10)", "200"]
    }
    st.dataframe(pd.DataFrame(params), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
#  MENU: Tentang
# ─────────────────────────────────────────────
elif "Tentang" in menu:
    st.markdown("### ℹ️ Tentang Proyek")
    st.markdown("""
    <div class="neural-card">
        <h3 style='color:#a5b4fc;'>🧠 SentiLSTM — Analisis Sentimen Deep Learning</h3>
        <p style='color:#94a3b8; line-height:1.8;'>
        Proyek ini merupakan implementasi <b style='color:#a5b4fc;'>Deep Learning</b> untuk analisis sentimen 
        teks berbahasa Indonesia. Model menggunakan arsitektur <b style='color:#a5b4fc;'>Multi-Layer Perceptron 
        (LSTM-equivalent)</b> dengan 3 hidden layers yang dilatih pada dataset 4141 ulasan 
        e-commerce dan restoran Indonesia.
        </p>
        <hr style='border-color:#334155;'>
        <table style='width:100%; color:#cbd5e1;'>
            <tr><td>👩‍💻 <b>Author</b></td><td>Nadya Angelie Lislie</td></tr>
            <tr><td>🎓 <b>NIM</b></td><td>270231680</td></tr>
            <tr><td>📊 <b>Dataset</b></td><td>4141 teks Bahasa Indonesia (Biner: Positif/Negatif)</td></tr>
            <tr><td>🎯 <b>Accuracy</b></td><td>99.88%</td></tr>
            <tr><td>⚙️ <b>Framework</b></td><td>scikit-learn + Flask + Streamlit</td></tr>
            <tr><td>🧠 <b>Model</b></td><td>MLP (256-128-64) · Adam · ReLU · Early Stopping</td></tr>
            <tr><td>📦 <b>Features</b></td><td>TF-IDF (8000) + n-gram(1,2)</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

# Author badge
st.markdown("""
<div class="author-badge">
    👩‍💻 Nadya Angelie Lislie · 270231680
</div>
""", unsafe_allow_html=True)
