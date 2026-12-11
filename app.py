"""
Flora Detector - Klasifikasi jenis bunga dengan CNN (Streamlit)
Tugas UAS Machine Learning

Jalankan:  streamlit run app.py
"""
import base64
import html
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ----------------------------------------------------------------------------
# Pengaturan
# ----------------------------------------------------------------------------
BASE_DIR    = Path(__file__).parent
MODEL_PATH  = BASE_DIR / "flowers_cnn_model.keras"
CONFIG_PATH = BASE_DIR / "model_config.json"
HERO_PATH   = BASE_DIR / "assets" / "hero.jpg"

LOW_CONFIDENCE  = 0.60    # di bawah ini, hasil ditandai "keyakinan rendah"
HIGH_CONFIDENCE = 0.85

# Warna dan keterangan tiap kelas (palet diambil dari gambar padang bunga)
FLOWERS = {
    "daisy":     {"emoji": "🌼", "color": "#F2B705", "indo": "Bunga Aster / Daisy",
                  "desc": "Bunga kecil berkelopak putih yang tersusun mengelilingi pusat berwarna kuning."},
    "dandelion": {"emoji": "🌿", "color": "#F28C28", "indo": "Dandelion",
                  "desc": "Bunga kuning cerah yang kelak berubah menjadi bola biji putih yang mudah tertiup angin."},
    "rose":      {"emoji": "🌹", "color": "#D81B7A", "indo": "Mawar",
                  "desc": "Bunga dengan kelopak berlapis-lapis dalam banyak warna, dikenal luas sebagai simbol keindahan."},
    "sunflower": {"emoji": "🌻", "color": "#E8A200", "indo": "Bunga Matahari",
                  "desc": "Bunga bertangkai tinggi dengan kepala besar berwarna kuning dan pusat cokelat."},
    "tulip":     {"emoji": "🌷", "color": "#6A4CC3", "indo": "Tulip",
                  "desc": "Bunga berbentuk cawan dengan kelopak halus, populer dalam beragam warna."},
}
DEFAULT_INFO = {"emoji": "🌸", "color": "#D81B7A", "indo": "", "desc": ""}


# ----------------------------------------------------------------------------
# Model dan prediksi
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model CNN...")
def load_model_and_config():
    model = tf.keras.models.load_model(MODEL_PATH)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return model, cfg


def preprocess(image, img_size):
    """Sama persis dengan saat training: RGB -> resize -> dibagi 255."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    arr = cv2.resize(np.array(image), (img_size, img_size))
    return arr.astype("float32")[np.newaxis, ...] / 255.0


@st.cache_data(show_spinner=False)
def predict(image_bytes):
    model, cfg = load_model_and_config()
    image = Image.open(BytesIO(image_bytes))
    probs = model.predict(preprocess(image, cfg["img_size"]), verbose=0)[0]
    return [float(p) for p in probs]


# ----------------------------------------------------------------------------
# Tampilan (CSS)
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

.stApp { font-family: 'Poppins', 'Segoe UI', sans-serif;
         background: linear-gradient(180deg, #FFF7EC 0%, #FDF0F6 55%, #F0F7EA 100%); }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1100px; padding-top: 1.2rem; padding-bottom: 3rem; }

/* ---------- Hero ---------- */
.hero { display: grid; grid-template-columns: 1.15fr .85fr; min-height: 320px;
        border-radius: 26px; overflow: hidden; margin-bottom: 1.6rem;
        background: linear-gradient(120deg, #16351F 0%, #3F2B78 58%, #C2185B 100%);
        box-shadow: 0 14px 40px rgba(76, 29, 100, .28); }
.hero-text { padding: 2.4rem 2.2rem; color: #fff; display: flex; flex-direction: column;
             justify-content: center; gap: .7rem; }
.hero-badge { align-self: flex-start; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
              border-radius: 999px; padding: .2rem .8rem; font-size: .78rem; letter-spacing: .04em; }
.hero-title { font-size: 2.6rem; line-height: 1.1; font-weight: 700; color: #fff; }
.hero-title span { background: linear-gradient(90deg, #FFB347, #FF6FA8);
                   -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero-sub { color: rgba(255,255,255,.88); font-size: 1rem; line-height: 1.55; max-width: 34rem; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .4rem; }
.chip { display: inline-flex; align-items: center; gap: .45rem; color: #fff; font-size: .82rem;
        background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
        border-radius: 999px; padding: .25rem .8rem; }
.chip i { width: .65rem; height: .65rem; border-radius: 50%; display: inline-block; }
.hero-img { background-size: cover; background-position: center 62%;
            -webkit-mask-image: linear-gradient(to right, transparent 0%, #000 42%);
            mask-image: linear-gradient(to right, transparent 0%, #000 42%); }

/* ---------- Kartu ---------- */
.st-key-left_card, .st-key-right_card {
    position: relative; overflow: hidden; background: #fff; border-radius: 22px;
    padding: 1.6rem 1.5rem 1.4rem; box-shadow: 0 8px 28px rgba(80, 40, 90, .10); }
.st-key-left_card::before, .st-key-right_card::before {
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 6px;
    background: linear-gradient(90deg, #F28C28, #D81B7A, #6A4CC3); }
.section-title { font-weight: 600; font-size: 1.05rem; color: #3B2A4A; margin-bottom: .2rem; }
.section-sub { color: #7A6B85; font-size: .85rem; margin-bottom: .6rem; }

[data-testid="stFileUploaderDropzone"] { border: 2px dashed #D81B7A; background: #FFF5FA; border-radius: 16px; }
[data-testid="stImage"] img { border-radius: 16px; box-shadow: 0 6px 20px rgba(0,0,0,.12); }
button[data-baseweb="tab"][aria-selected="true"] { color: #D81B7A; }
[data-baseweb="tab-highlight"] { background-color: #D81B7A; }

/* ---------- Hasil ---------- */
.eyebrow { font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: #8B7B95; font-weight: 600; }
.flower-row { display: flex; align-items: center; gap: .9rem; margin: .5rem 0 .2rem; }
.flower-emoji { font-size: 3rem; line-height: 1; }
.flower-name { font-size: 2rem; font-weight: 700; line-height: 1.1; }
.flower-indo { color: #7A6B85; font-size: .9rem; }
.conf-badge { display: inline-block; padding: .2rem .8rem; border-radius: 999px; color: #fff;
              font-size: .8rem; font-weight: 600; margin: .5rem 0 .3rem; }
.flower-desc { color: #4A3F55; font-size: .92rem; line-height: 1.55; margin: .3rem 0 1rem; }
.prow { display: grid; grid-template-columns: 8.2rem 1fr 3.6rem; align-items: center; gap: .6rem; margin: .38rem 0; }
.pname { font-size: .88rem; color: #3B2A4A; }
.ptrack { background: #F1EAF3; border-radius: 999px; height: .7rem; overflow: hidden; }
.pfill { height: 100%; border-radius: 999px; }
.pval { text-align: right; font-size: .85rem; color: #5A4D66; font-variant-numeric: tabular-nums; }
.notice { background: #FFF3E0; border-left: 5px solid #F28C28; border-radius: 12px;
          padding: .7rem .9rem; color: #6B4A12; font-size: .88rem; margin-top: 1rem; line-height: 1.5; }
.empty { text-align: center; padding: 2.2rem 1rem 1.6rem; color: #6D5F78; }
.empty .big { font-size: 3.6rem; }
.empty .t { font-weight: 600; font-size: 1.1rem; color: #3B2A4A; margin: .4rem 0 .3rem; }
.tips { text-align: left; display: inline-block; font-size: .88rem; line-height: 1.7; margin-top: .6rem; }
.footer { text-align: center; color: #8B7B95; font-size: .82rem; margin-top: 2rem; }

@media (max-width: 760px) {
    .hero { grid-template-columns: 1fr; }
    .hero-img { min-height: 170px; -webkit-mask-image: none; mask-image: none; }
    .hero-title { font-size: 2rem; }
    .prow { grid-template-columns: 6.6rem 1fr 3.2rem; }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def render_hero():
    if HERO_PATH.exists():
        b64 = base64.b64encode(HERO_PATH.read_bytes()).decode()
        img_css = f"background-image: url('data:image/jpeg;base64,{b64}');"
    else:  # cadangan bila gambar tidak ada
        img_css = "background-image: linear-gradient(135deg, #F28C28, #D81B7A, #6A4CC3);"

    chips = "".join(
        f'<span class="chip"><i style="background:{v["color"]}"></i>{k.title()}</span>'
        for k, v in FLOWERS.items()
    )
    st.markdown(
        '<div class="hero"><div class="hero-text">'
        '<span class="hero-badge">🌸 CNN · Klasifikasi Citra</span>'
        '<div class="hero-title">Flora <span>Detector</span></div>'
        '<div class="hero-sub">Unggah foto bunga, lalu model Convolutional Neural Network '
        'akan mengenali jenisnya dan menampilkan tingkat keyakinannya.</div>'
        f'<div class="chips">{chips}</div></div>'
        f'<div class="hero-img" style="{img_css}"></div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Komponen hasil
# ----------------------------------------------------------------------------
def render_empty():
    st.markdown(
        '<div class="empty"><div class="big">🌸</div>'
        '<div class="t">Menunggu foto bunga</div>'
        '<div>Hasil deteksi akan muncul di sini.</div>'
        '<div class="tips">• Pastikan bunga terlihat jelas dan terang<br>'
        '• Posisikan bunga di tengah foto<br>'
        '• Model mengenali 5 jenis: daisy, dandelion, rose, sunflower, tulip</div></div>',
        unsafe_allow_html=True,
    )


def render_result(names, probs):
    best = int(np.argmax(probs))
    name, conf = names[best], probs[best]
    info = FLOWERS.get(name, DEFAULT_INFO)

    if conf >= HIGH_CONFIDENCE:
        level, badge_color = "Keyakinan tinggi", "#2E7D32"
    elif conf >= LOW_CONFIDENCE:
        level, badge_color = "Keyakinan sedang", "#F28C28"
    else:
        level, badge_color = "Keyakinan rendah", "#C62828"

    rows = ""
    for n, p in sorted(zip(names, probs), key=lambda x: -x[1]):
        i = FLOWERS.get(n, DEFAULT_INFO)
        rows += (
            f'<div class="prow"><span class="pname">{i["emoji"]} {html.escape(n.title())}</span>'
            f'<div class="ptrack"><div class="pfill" style="width:{p * 100:.1f}%;background:{i["color"]}"></div></div>'
            f'<span class="pval">{p * 100:.1f}%</span></div>'
        )

    notice = ""
    if conf < LOW_CONFIDENCE:
        notice = (
            '<div class="notice"><b>Hasil kurang meyakinkan.</b> Foto mungkin bukan salah satu dari 5 jenis '
            'bunga yang dikenal model, atau bunganya kurang jelas. Coba foto lain yang lebih fokus.</div>'
        )

    st.markdown(
        '<div class="eyebrow">Hasil Deteksi</div>'
        f'<div class="flower-row"><div class="flower-emoji">{info["emoji"]}</div><div>'
        f'<div class="flower-name" style="color:{info["color"]}">{html.escape(name.title())}</div>'
        f'<div class="flower-indo">{html.escape(info["indo"])}</div></div></div>'
        f'<span class="conf-badge" style="background:{badge_color}">{level} · {conf * 100:.1f}%</span>'
        f'<div class="flower-desc">{html.escape(info["desc"])}</div>'
        '<div class="eyebrow" style="margin-bottom:.3rem">Probabilitas Tiap Kelas</div>'
        f'{rows}{notice}',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Halaman utama
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Flora Detector | Klasifikasi Bunga CNN", page_icon="🌸", layout="wide")
    inject_css()
    render_hero()

    if not (MODEL_PATH.exists() and CONFIG_PATH.exists()):
        st.error(
            "File model belum ditemukan. Letakkan `flowers_cnn_model.keras` dan `model_config.json` "
            "(dari folder `hasil_flowers` di Google Drive) di folder yang sama dengan `app.py`."
        )
        st.stop()

    model, cfg = load_model_and_config()
    names = cfg["class_names"]

    left, right = st.columns(2, gap="large")

    # ---- Kolom kiri: input foto ----
    data = None
    with left:
        with st.container(key="left_card"):
            st.markdown('<div class="section-title">1 · Pilih Foto Bunga</div>'
                        '<div class="section-sub">Unggah dari perangkat atau ambil langsung lewat kamera.</div>',
                        unsafe_allow_html=True)
            tab_upload, tab_camera = st.tabs(["📁 Unggah Foto", "📷 Kamera"])
            with tab_upload:
                uploaded = st.file_uploader("Foto bunga", type=["jpg", "jpeg", "png"],
                                            label_visibility="collapsed")
            with tab_camera:
                snapshot = st.camera_input("Ambil foto", label_visibility="collapsed")

            source = uploaded if uploaded is not None else snapshot
            if source is not None:
                data = source.getvalue()
                try:
                    preview = ImageOps.exif_transpose(Image.open(BytesIO(data)))
                    st.image(preview, width="stretch")
                except Exception:
                    data = None
                    st.error("File tidak dapat dibaca sebagai gambar. Coba file JPG atau PNG lain.")

    # ---- Kolom kanan: hasil ----
    with right:
        with st.container(key="right_card"):
            if data is None:
                render_empty()
            else:
                with st.spinner("Menganalisis foto..."):
                    probs = predict(data)
                render_result(names, probs)

    # ---- Info model ----
    with st.expander("ℹ️ Tentang model"):
        acc = cfg.get("test_accuracy")
        acc_txt = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "-"
        st.markdown(
            f"- **Metode:** Convolutional Neural Network (CNN)\n"
            f"- **Dataset:** Flowers Recognition (Kaggle), 5 kelas\n"
            f"- **Ukuran input:** {cfg['img_size']} × {cfg['img_size']} piksel (RGB)\n"
            f"- **Akurasi pada data test:** {acc_txt}\n"
            f"- **Kelas:** {', '.join(names)}\n\n"
            "Model hanya mengenal 5 jenis bunga di atas. Foto objek lain tetap akan diklasifikasikan "
            "ke salah satu dari kelas tersebut, sehingga perhatikan tingkat keyakinannya."
        )

    st.markdown('<div class="footer">Tugas UAS Machine Learning · POLINEMA</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
