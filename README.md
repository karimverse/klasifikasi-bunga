# Flora Detector - Klasifikasi Jenis Bunga (CNN)

Website deteksi jenis bunga (daisy, dandelion, rose, sunflower, tulip) menggunakan model CNN dan Streamlit.

## Menjalankan di komputer sendiri
```bash
python -m venv venv
source venv/Scripts/activate        # Git Bash di Windows
pip install -r requirements.txt
streamlit run app.py
```

## File yang dibutuhkan
- `flowers_cnn_model.keras` dan `model_config.json` (dari folder `hasil_flowers` di Google Drive)
- `assets/hero.jpg` (gambar header)
