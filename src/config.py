"""Konfigurasi terpusat untuk pipeline Text-to-Image cGAN + CLIP."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Direktori proyek & artefak output
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

CAPTIONS_CSV: Path = OUTPUT_DIR / "sneakers_captions.csv"
GENERATOR_WEIGHTS: Path = OUTPUT_DIR / "generator_sneakers.pth"
DISCRIMINATOR_WEIGHTS: Path = OUTPUT_DIR / "discriminator_sneakers.pth"
TRAINING_HISTORY_JSON: Path = OUTPUT_DIR / "training_history.json"
LOSS_PLOT_PATH: Path = OUTPUT_DIR / "grafik_loss.png"
QUALITATIVE_PLOT_PATH: Path = OUTPUT_DIR / "hasil_generate.png"
FID_REPORT_PATH: Path = OUTPUT_DIR / "fid_score.txt"

# Dataset & Sampling
KAGGLE_DATASET: str = "nikolasgegenava/sneakers-classification"
VALID_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp"}
MAX_SAMPLES: int = 3000
RANDOM_SEED: int = 42

# Preprocessing Citra
IMAGE_SIZE: int = 64
IMAGE_CHANNELS: int = 3

# Pretrained Models
BLIP_MODEL_NAME: str = "Salesforce/blip-image-captioning-base"
BLIP_BATCH_SIZE: int = 16

CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
CLIP_BATCH_SIZE: int = 64

# Arsitektur cGAN
NOISE_DIM: int = 100
CLIP_EMBED_DIM: int = 512
TEXT_PROJ_DIM: int = 128
GEN_FEATURE_MAP: int = 64
DISC_FEATURE_MAP: int = 64

# Hyperparameter Pelatihan
BATCH_SIZE: int = 64
NUM_EPOCHS: int = 80
LEARNING_RATE: float = 0.0002
BETA1: float = 0.5
BETA2: float = 0.999
REAL_LABEL_SMOOTH: float = 0.9
FAKE_LABEL: float = 0.0
NUM_WORKERS: int = 0  # Wajib 0 di Windows untuk menghindari error multiprocessing

# Evaluasi Jurnal
FID_NUM_SAMPLES: int = 960
QUALITATIVE_PROMPTS: list[str] = [
    "Adidas Ultraboost sneakers, a sleek triple black running shoe with white boost midsole",
    "Air Jordan 1 High sneakers, a bright red and white leather high-top basketball shoe",
    "New Balance 550 sneakers, a vintage white and forest green low-top leather shoe",
    "Nike Air Max 90 sneakers, a grey and neon yellow athletic running shoe",
]


def configure_logging(level: int = logging.INFO) -> None:
    """Mengatur format logging konsol secara seragam."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_output_dir(output_dir: Path = OUTPUT_DIR) -> Path:
    """Memastikan direktori output tersedia sebelum menyimpan artefak."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_device() -> torch.device:
    """Mengembalikan device CUDA jika tersedia, atau CPU sebagai fallback."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info("Menggunakan GPU CUDA: %s (VRAM: %.2f GB)", gpu_name, vram_gb)
        return device

    logger.warning(
        "CUDA tidak terdeteksi! Berjalan di CPU — pastikan PyTorch CUDA sudah terpasang."
    )
    return torch.device("cpu")


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Mengunci random seed untuk reprodusibilitas eksperimen."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
