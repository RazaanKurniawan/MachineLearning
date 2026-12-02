# Pembangunan Sistem Text-to-Image Berbasis Transformer dan Conditional GAN pada Dataset Citra Objek Tunggal

Proyek PyTorch modular untuk publikasi jurnal ilmiah yang mengintegrasikan **CLIP Transformer Text Encoder** (`openai/clip-vit-base-patch32`), **BLIP Auto-Captioning** (`Salesforce/blip-image-captioning-base`), dan **Conditional GAN (cGAN)** pada dataset **Kaggle Popular Sneakers Classification** (`nikolasgegenava/sneakers-classification`).

## Struktur Direktori

```text
.
├── output/
│   ├── .gitkeep
│   ├── sneakers_captions.csv      # Dihasilkan oleh src/prepare_data.py
│   ├── generator_sneakers.pth     # Dihasilkan oleh src/train.py
│   ├── discriminator_sneakers.pth # Dihasilkan oleh src/train.py
│   ├── training_history.json      # Dihasilkan oleh src/train.py
│   ├── grafik_loss.png            # Dihasilkan oleh src/evaluate.py (300 DPI)
│   ├── hasil_generate.png         # Dihasilkan oleh src/evaluate.py (300 DPI)
│   └── fid_score.txt              # Dihasilkan oleh src/evaluate.py
├── src/
│   ├── __init__.py
│   ├── config.py                  # Hyperparameter, path, seed, & device CUDA
│   ├── dataset.py                 # PyTorch Dataset & normalisasi 64x64 [-1, 1]
│   ├── models.py                  # CLIPTextEncoder (frozen), Generator, Discriminator
│   ├── prepare_data.py            # Download kagglehub + sampling 3.000 + BLIP fp16
│   ├── train.py                   # Pelatihan cGAN 80 epoch (BCE, Adam, label smoothing 0.9)
│   └── evaluate.py                # Grafik loss, uji kualitatif 4 prompt, & Skor FID (960+ sampel)
├── requirements.txt
└── README.md
```

## Setup Environment (Windows + NVIDIA RTX GPU)

1. Buat dan aktifkan virtual environment di PowerShell:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
   > **Catatan Kompatibilitas Python:** Indeks wheel resmi PyTorch `cu121` mendukung hingga **Python 3.12**. Jika sistem Anda menggunakan **Python 3.14**, Anda disarankan membuat `venv` dengan Python 3.11/3.12 (mis. `py -3.11 -m venv venv`), atau gunakan indeks wheel CUDA yang lebih baru (`cu126` / `cu128`) yang menyediakan build untuk Python versi terbaru.

2. Instal PyTorch dan TorchVision versi CUDA terlebih dahulu agar GPU RTX terdeteksi:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
   *(Alternatif jika menggunakan Python 3.14+: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`)*

3. Instal seluruh pustaka pendukung:
   ```powershell
   pip install -r requirements.txt
   ```

4. Verifikasi CUDA aktif di PyTorch:
   ```powershell
   python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```

## Urutan Eksekusi Pipeline

Jalankan ketiga skrip secara berurutan dari root folder proyek:

1. **Tahap 1 — Data Ingestion & Auto-Captioning BLIP (maks. 3.000 citra, `random_state=42`):**
   ```powershell
   python src/prepare_data.py
   ```
   Output: `output/sneakers_captions.csv`

2. **Tahap 2 — Pelatihan Conditional GAN + CLIP Text Encoder (80 epoch, `batch_size=64`, `num_workers=0`):**
   ```powershell
   python src/train.py
   ```
   Output: `output/generator_sneakers.pth`, `output/discriminator_sneakers.pth`, `output/training_history.json`

3. **Tahap 3 — Evaluasi & Artefak Publikasi Jurnal:**
   ```powershell
   python src/evaluate.py
   ```
   Output:
   - `output/grafik_loss.png` (300 DPI)
   - `output/hasil_generate.png` (300 DPI, 4 prompt baru yang tidak pernah dilihat saat training)
   - `output/fid_score.txt` + cetak **Skor FID** (InceptionV3 `feature=2048`, minimal 960 sampel) ke terminal.
