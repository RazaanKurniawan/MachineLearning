"""Tahap 2: Pelatihan Conditional GAN (cGAN) dengan CLIP Text Encoder (frozen)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

# Memastikan root proyek masuk sys.path saat dijalankan sebagai `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    BETA1,
    BETA2,
    CLIP_BATCH_SIZE,
    FAKE_LABEL,
    LEARNING_RATE,
    NOISE_DIM,
    NUM_EPOCHS,
    NUM_WORKERS,
    OUTPUT_DIR,
    RANDOM_SEED,
    REAL_LABEL_SMOOTH,
    configure_logging,
    ensure_output_dir,
    get_device,
    set_seed,
)
from src.dataset import SneakersCaptionDataset, get_image_transform
from src.models import CLIPTextEncoder, Discriminator, Generator, weights_init

logger = logging.getLogger(__name__)


def extract_clip_embeddings(captions: list[str], device: torch.device) -> torch.Tensor:
    """Mengekstrak embedding teks CLIP (512-dim) lalu membebaskan CLIP dari GPU."""
    clip_encoder: CLIPTextEncoder | None = None
    try:
        clip_encoder = CLIPTextEncoder().to(device)
        embeddings = clip_encoder.encode_all_captions(
            captions=captions,
            device=device,
            batch_size=CLIP_BATCH_SIZE,
        )
    finally:
        if clip_encoder is not None:
            del clip_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("CLIP Text Encoder dibersihkan dari VRAM sebelum training cGAN.")
    return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Melatih Conditional GAN (cGAN) untuk Text-to-Image Sneakers."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=f"Jumlah epoch pelatihan (default: {NUM_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Ukuran batch pelatihan (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help=f"Learning rate Adam (default: {LEARNING_RATE}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Direktori input CSV & penyimpanan model/riwayat (default: {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path CSV eksplisit (jika kosong akan membaca <output-dir>/sneakers_captions.csv).",
    )
    parser.add_argument(
        "--save-checkpoints",
        type=int,
        nargs="*",
        default=[],
        help="Daftar epoch untuk menyimpan checkpoint bobot (mis. --save-checkpoints 80 150).",
    )
    parser.add_argument(
        "--preload-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preload citra 64x64 ke RAM untuk mempercepat epoch training di Windows.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    set_seed(args.seed)

    output_dir = ensure_output_dir(args.output_dir)
    csv_path = args.csv if args.csv is not None else (output_dir / "sneakers_captions.csv")
    gen_weights_path = output_dir / "generator_sneakers.pth"
    disc_weights_path = output_dir / "discriminator_sneakers.pth"
    history_json_path = output_dir / "training_history.json"
    checkpoint_epochs = sorted(set(args.save_checkpoints))

    device = get_device()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"File dataset caption tidak ditemukan: {csv_path}. "
            "Jalankan `python src/prepare_data.py` terlebih dahulu."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"File CSV kosong: {csv_path}")

    logger.info("Memuat %d data dari %s", len(df), csv_path)
    text_embeddings = extract_clip_embeddings(
        captions=df["caption"].astype(str).tolist(),
        device=device,
    )

    dataset = SneakersCaptionDataset(
        csv_path=csv_path,
        transform=get_image_transform(),
        text_embeddings=text_embeddings,
        dataframe=df,
        preload_images=args.preload_images,
    )

    drop_last = len(dataset) >= args.batch_size
    if not drop_last:
        logger.warning(
            "Jumlah data (%d) lebih kecil dari batch_size (%d); drop_last diatur ke False.",
            len(dataset),
            args.batch_size,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=drop_last,
        pin_memory=(device.type == "cuda"),
    )

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    criterion = nn.BCELoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(BETA1, BETA2))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(BETA1, BETA2))

    history_g_loss: list[float] = []
    history_d_loss: list[float] = []

    logger.info(
        "Memulai pelatihan cGAN: %d epoch, %d batch/epoch (batch_size=%d, num_workers=%d, checkpoints=%s)",
        args.epochs,
        len(dataloader),
        args.batch_size,
        NUM_WORKERS,
        checkpoint_epochs,
    )

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()

        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        num_batches = 0

        progress = tqdm(
            dataloader,
            desc=f"Epoch [{epoch:03d}/{args.epochs:03d}]",
            unit="batch",
            leave=False,
        )

        for real_images, batch_text_emb in progress:
            real_images = real_images.to(device, non_blocking=True)
            batch_text_emb = batch_text_emb.to(device, non_blocking=True)
            curr_batch = real_images.size(0)

            real_targets = torch.full(
                (curr_batch,), REAL_LABEL_SMOOTH, dtype=torch.float32, device=device
            )
            fake_targets = torch.full(
                (curr_batch,), FAKE_LABEL, dtype=torch.float32, device=device
            )
            gen_targets = torch.ones(curr_batch, dtype=torch.float32, device=device)

            # ------------------------------------------------------------------
            # 1. Update Discriminator: maksimalkan log(D(x, t)) + log(1 - D(G(z, t), t))
            # ------------------------------------------------------------------
            optimizer_d.zero_grad(set_to_none=True)

            out_real = discriminator(real_images, batch_text_emb)
            loss_d_real = criterion(out_real, real_targets)

            # Matching-aware loss: citra asli dengan teks salah agar cGAN patuh pada kondisi teks
            if curr_batch > 1:
                mismatched_text = torch.roll(batch_text_emb, shifts=1, dims=0)
                out_wrong = discriminator(real_images, mismatched_text)
                loss_d_wrong = criterion(out_wrong, fake_targets)
            else:
                loss_d_wrong = torch.tensor(0.0, device=device)

            noise = torch.randn(curr_batch, NOISE_DIM, device=device)
            fake_images = generator(noise, batch_text_emb)
            out_fake = discriminator(fake_images.detach(), batch_text_emb)
            loss_d_fake = criterion(out_fake, fake_targets)

            loss_d = loss_d_real + 0.5 * (loss_d_fake + loss_d_wrong)
            loss_d.backward()
            optimizer_d.step()

            # ------------------------------------------------------------------
            # 2. Update Generator: maksimalkan log(D(G(z, t), t))
            # ------------------------------------------------------------------
            optimizer_g.zero_grad(set_to_none=True)

            noise_g = torch.randn(curr_batch, NOISE_DIM, device=device)
            generated_for_g = generator(noise_g, batch_text_emb)
            out_g = discriminator(generated_for_g, batch_text_emb)
            loss_g = criterion(out_g, gen_targets)
            loss_g.backward()
            optimizer_g.step()

            epoch_d_loss += float(loss_d.item())
            epoch_g_loss += float(loss_g.item())
            num_batches += 1

            progress.set_postfix(
                d_loss=f"{loss_d.item():.4f}",
                g_loss=f"{loss_g.item():.4f}",
            )

        avg_d_loss = epoch_d_loss / max(1, num_batches)
        avg_g_loss = epoch_g_loss / max(1, num_batches)
        history_d_loss.append(avg_d_loss)
        history_g_loss.append(avg_g_loss)

        logger.info(
            "Epoch [%03d/%03d] | D_Loss: %.4f | G_Loss: %.4f",
            epoch,
            args.epochs,
            avg_d_loss,
            avg_g_loss,
        )

        if epoch in checkpoint_epochs:
            ckpt_gen = output_dir / f"generator_epoch_{epoch}.pth"
            ckpt_disc = output_dir / f"discriminator_epoch_{epoch}.pth"
            torch.save(generator.state_dict(), ckpt_gen)
            torch.save(discriminator.state_dict(), ckpt_disc)
            logger.info("Checkpoint epoch %d disimpan: %s", epoch, ckpt_gen)

    # Simpan bobot akhir model dan riwayat pelatihan
    torch.save(generator.state_dict(), gen_weights_path)
    torch.save(discriminator.state_dict(), disc_weights_path)

    history_payload = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "num_samples": len(dataset),
        "saved_checkpoints": checkpoint_epochs,
        "generator_loss": history_g_loss,
        "discriminator_loss": history_d_loss,
    }
    with history_json_path.open("w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    logger.info("Bobot Generator akhir disimpan ke: %s", gen_weights_path)
    logger.info("Bobot Discriminator akhir disimpan ke: %s", disc_weights_path)
    logger.info("Riwayat loss disimpan ke: %s", history_json_path)


if __name__ == "__main__":
    main()
