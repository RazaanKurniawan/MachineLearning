"""Tahap 1: Unduh dataset Kaggle, sampling citra, dan auto-captioning BLIP."""

from __future__ import annotations

import argparse
import gc
import logging
import re
import sys
from pathlib import Path

# Memastikan root proyek masuk sys.path saat dijalankan sebagai `python src/prepare_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import kagglehub
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

from src.config import (
    BLIP_BATCH_SIZE,
    BLIP_MODEL_NAME,
    CAPTIONS_CSV,
    KAGGLE_DATASET,
    MAX_SAMPLES,
    RANDOM_SEED,
    VALID_IMAGE_EXTENSIONS,
    configure_logging,
    ensure_output_dir,
    get_device,
    set_seed,
)

logger = logging.getLogger(__name__)

# Pola regex kata kunci non-objek tunggal (manusia/pemakaian) untuk pembersihan Skenario 2
SINGLE_OBJECT_FILTER_PATTERN = re.compile(
    r"\b(man|woman|person|wearing|standing|holding)\b",
    re.IGNORECASE,
)


def format_model_name(folder_name: str) -> str:
    """Mengubah nama folder model sepatu menjadi teks yang rapi (Title Case)."""
    cleaned = folder_name.replace("_", " ").replace("-", " ").strip()
    return " ".join(cleaned.split()).title()


def build_combined_caption(model_name: str, blip_caption: str) -> str:
    """Menggabungkan nama model sepatu dengan deskripsi visual dari BLIP."""
    clean_blip = " ".join(blip_caption.strip().split())
    if model_name.lower().endswith("sneakers"):
        prefix = model_name
    else:
        prefix = f"{model_name} sneakers"
    return f"{prefix}, {clean_blip}" if clean_blip else prefix


def scan_sneaker_images(dataset_dir: Path) -> pd.DataFrame:
    """Memindai direktori dataset secara rekursif untuk mengumpulkan path dan label folder."""
    records: list[dict[str, str]] = []
    for path in dataset_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith("._") or "__MACOSX" in path.parts:
            continue
        if path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            continue

        rel_path = path.relative_to(dataset_dir).as_posix()
        raw_folder = path.parent.name if path.parent != dataset_dir else "Unknown"
        records.append(
            {
                "rel_path": rel_path,
                "image_path": str(path.resolve()),
                "model_name": format_model_name(raw_folder),
            }
        )

    if not records:
        raise RuntimeError(
            f"Tidak ditemukan citra valid ({sorted(VALID_IMAGE_EXTENSIONS)}) di {dataset_dir}."
        )

    df = pd.DataFrame(records).sort_values("rel_path").reset_index(drop=True)
    return df[["image_path", "model_name"]]


def load_blip_model(
    model_name: str,
    device: torch.device,
) -> tuple[BlipProcessor, BlipForConditionalGeneration]:
    """Memuat model BLIP dengan presisi float16 di GPU CUDA agar hemat VRAM."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    logger.info("Memuat model BLIP (%s) dengan dtype=%s...", model_name, dtype)
    processor = BlipProcessor.from_pretrained(model_name)

    try:
        model = BlipForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
        )
    except TypeError:
        model = BlipForConditionalGeneration.from_pretrained(
            model_name,
            dtype=dtype,
        )

    model = model.to(device)
    model.eval()
    return processor, model


def generate_captions(
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = BLIP_BATCH_SIZE,
    model_name: str = BLIP_MODEL_NAME,
    repetition_penalty: float = 1.0,
) -> pd.DataFrame:
    """Menjalankan auto-captioning BLIP secara batch dan membebaskan memori GPU setelah selesai."""
    processor: BlipProcessor | None = None
    model: BlipForConditionalGeneration | None = None
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    results: list[dict[str, str]] = []
    skipped_corrupt = 0

    try:
        processor, model = load_blip_model(model_name=model_name, device=device)
        total_batches = (len(df) + batch_size - 1) // batch_size

        for start in tqdm(
            range(0, len(df), batch_size),
            total=total_batches,
            desc="Auto-Captioning BLIP",
            unit="batch",
        ):
            batch_df = df.iloc[start : start + batch_size]
            pil_images: list[Image.Image] = []
            valid_rows: list[tuple[str, str]] = []

            for row in batch_df.itertuples(index=False):
                try:
                    with Image.open(row.image_path) as img:
                        pil_images.append(img.convert("RGB"))
                    valid_rows.append((row.image_path, row.model_name))
                except (OSError, UnidentifiedImageError) as exc:
                    skipped_corrupt += 1
                    logger.warning("Melewati citra rusak '%s': %s", row.image_path, exc)

            if not pil_images:
                continue

            inputs = processor(images=pil_images, return_tensors="pt")
            inputs = {
                k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
                for k, v in inputs.items()
            }

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    repetition_penalty=repetition_penalty,
                )

            decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
            for (img_path, sneaker_model), blip_text in zip(valid_rows, decoded):
                clean_blip = " ".join(blip_text.strip().split())
                combined = build_combined_caption(sneaker_model, clean_blip)
                results.append(
                    {
                        "image_path": img_path,
                        "model_name": sneaker_model,
                        "blip_caption": clean_blip,
                        "caption": combined,
                    }
                )
    finally:
        # Bersihkan memori GPU agar VRAM kembali kosong untuk tahap training
        if model is not None:
            del model
        if processor is not None:
            del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("Model BLIP dihapus dari memori GPU dan CUDA cache dikosongkan.")

    if skipped_corrupt > 0:
        logger.warning("Total citra rusak yang dilewati: %d", skipped_corrupt)

    if not results:
        raise RuntimeError("Tidak ada caption yang berhasil dibuat.")

    return pd.DataFrame(results)


def filter_single_object_captions(df: pd.DataFrame) -> pd.DataFrame:
    """Membuang baris caption yang mengandung noise manusia/pemakaian."""
    before_count = len(df)
    has_noise = df["blip_caption"].astype(str).str.contains(
        SINGLE_OBJECT_FILTER_PATTERN, regex=True
    ) | df["caption"].astype(str).str.contains(SINGLE_OBJECT_FILTER_PATTERN, regex=True)

    df_clean = df[~has_noise].reset_index(drop=True)
    removed_count = before_count - len(df_clean)
    logger.info(
        "Filter objek tunggal: total awal=%d | dibuang=%d | bersih=%d",
        before_count,
        removed_count,
        len(df_clean),
    )
    if df_clean.empty:
        raise RuntimeError("Seluruh baris terhapus oleh filter objek tunggal.")
    return df_clean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Data Ingestion & Auto-Captioning BLIP untuk dataset Sneakers Kaggle."
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=MAX_SAMPLES,
        help=(
            f"Jumlah maksimum sampel citra (default: {MAX_SAMPLES}; "
            "isi <= 0 untuk menggunakan seluruh citra)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BLIP_BATCH_SIZE,
        help=f"Ukuran batch inferensi BLIP (default: {BLIP_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Parameter repetition_penalty pada BLIP generate() (default: 1.0).",
    )
    parser.add_argument(
        "--filter-single-object",
        action="store_true",
        help="Buang caption yang mengandung kata man, woman, person, wearing, standing, atau holding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed untuk sampling (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Direktori output alternatif (mis. output_v2) untuk menyimpan sneakers_captions.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Path output CSV eksplisit (default: {CAPTIONS_CSV}).",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    set_seed(args.seed)

    if args.output is not None:
        output_csv = args.output
    elif args.output_dir is not None:
        output_csv = args.output_dir / "sneakers_captions.csv"
    else:
        output_csv = CAPTIONS_CSV

    ensure_output_dir(output_csv.parent)
    device = get_device()

    logger.info("Mengunduh/memverifikasi dataset Kaggle: %s", KAGGLE_DATASET)
    try:
        dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as exc:
        logger.error(
            "Gagal mengunduh dataset Kaggle '%s'. Pastikan koneksi internet aktif "
            "dan kredensial Kaggle valid jika diperlukan. Detail: %s",
            KAGGLE_DATASET,
            exc,
        )
        raise

    logger.info("Dataset tersedia di: %s", dataset_path)
    df_all = scan_sneaker_images(dataset_path)
    logger.info(
        "Ditemukan %d citra valid pada %d kategori model sepatu.",
        len(df_all),
        df_all["model_name"].nunique(),
    )

    if args.max_samples <= 0 or args.max_samples >= len(df_all):
        df_sampled = df_all.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        logger.info("Menggunakan seluruh %d citra (shuffled, random_state=%d).", len(df_sampled), args.seed)
    else:
        df_sampled = df_all.sample(n=args.max_samples, random_state=args.seed).reset_index(drop=True)
        logger.info("Mengambil %d sampel acak (random_state=%d).", args.max_samples, args.seed)

    logger.info("Parameter BLIP: repetition_penalty=%.2f", args.repetition_penalty)
    df_captions = generate_captions(
        df=df_sampled,
        device=device,
        batch_size=args.batch_size,
        repetition_penalty=args.repetition_penalty,
    )

    if args.filter_single_object:
        df_captions = filter_single_object_captions(df_captions)

    df_captions.to_csv(output_csv, index=False, encoding="utf-8")
    logger.info("Berhasil menyimpan %d baris caption ke: %s", len(df_captions), output_csv)


if __name__ == "__main__":
    main()
