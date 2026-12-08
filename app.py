import re
import unicodedata

import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "sovi10223022/indobert-spam-judol"

KAMUS = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "bgt": "banget", "udh": "sudah", "sdh": "sudah", "udah": "sudah",
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena",
    "tdk": "tidak", "jgn": "jangan", "klo": "kalau", "kalo": "kalau",
    "gw": "saya", "gue": "saya", "lu": "kamu", "loe": "kamu",
    "tp": "tapi", "sy": "saya", "aja": "saja", "dr": "dari",
}


@st.cache_resource(show_spinner="Memuat model IndoBERT...")
def muat_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tok, model


def bersihkan(teks):
    teks = re.sub(r":[a-zA-Z0-9_\-]+:", "", str(teks))
    teks = unicodedata.normalize("NFKC", teks).lower()
    teks = re.sub(r"[^a-z0-9\s]", "", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return " ".join(KAMUS.get(k, k) for k in teks.split())


def prediksi(teks, tok, model):
    e = tok(bersihkan(teks), return_tensors="pt", truncation=True, max_length=48)
    with torch.no_grad():
        p = torch.softmax(model(**e).logits, dim=1)[0]
    return float(p[1])


st.set_page_config(page_title="Deteksi Spam Judol", page_icon="🛡️")
st.title("Deteksi Spam Promosi Judi Online pada Live Chat YouTube")
st.write(
    "Model IndoBERT hasil fine-tuning. Masukkan pesan live chat, lalu lihat "
    "apakah pesan itu termasuk promosi judi online."
)

tok, model = muat_model()
tab1, tab2 = st.tabs(["Satu pesan", "Banyak pesan"])

with tab1:
    teks = st.text_area("Pesan live chat", placeholder="Contoh: Main PAS4D gampang menangnya")
    if st.button("Prediksi", key="satu"):
        if teks.strip():
            p = prediksi(teks, tok, model)
            if p >= 0.5:
                st.error(f"SPAM promosi judol (skor {p:.2%})")
            else:
                st.success(f"Normal (skor spam {p:.2%})")
        else:
            st.warning("Isi pesannya dulu.")

with tab2:
    banyak = st.text_area("Satu pesan per baris", height=200, key="banyak")
    if st.button("Prediksi semua", key="semua"):
        baris = [b.strip() for b in banyak.splitlines() if b.strip()]
        if baris:
            skor = [prediksi(b, tok, model) for b in baris]
            hasil = pd.DataFrame({
                "Pesan": baris,
                "Skor spam": [round(s, 3) for s in skor],
                "Label": ["Spam" if s >= 0.5 else "Normal" for s in skor],
            })
            st.dataframe(hasil, use_container_width=True)
            st.write(hasil["Label"].value_counts())
        else:
            st.warning("Isi minimal satu baris.")

st.caption(
    "Catatan: model dilatih pada data live chat satu siaran YouTube dengan 30 pesan spam unik, "
    "sehingga hasilnya belum tentu berlaku pada video lain."
)
