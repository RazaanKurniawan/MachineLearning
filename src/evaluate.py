"""Tahap 3: Evaluasi model cGAN dan pembuatan artefak bukti untuk jurnal ilmiah."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Memastikan root proyek masuk sys.path saat dijalankan sebagai `python src/evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    FID_NUM_SAMPLES,
    NOISE_DIM,
    NUM_WORKERS,
    OUTPUT_DIR,
    QUALITATIVE_PROMPTS,
    RANDOM_SEED,
    configure_logging,
    ensure_output_dir,
    get_device,
    set_seed,
)
from src.dataset import SneakersCaptionDataset, get_image_transform
from src.models import CLIPTextEncoder, Generator

logger = logging.getLogger(__name__)


def denormalize_to_uint8(images: torch.Tensor) -> torch.Tensor:
    """Mengonversi tensor citra rentang [-1, 1] menjadi uint8 rentang [0, 255]."""
    scaled = (images.clamp(-1.0, 1.0) + 1.0) * 127.5
    return scaled.round().clamp(0, 255).to(torch.uint8)


def plot_loss_curve(
    history_path: Path,
    output_path: Path,
    checkpoint_epochs: list[int] | None = None,
) -> dict:
    """Membuat grafik kurva Generator Loss vs Discriminator Loss (300 DPI)."""
    if not history_path.exists():
        raise FileNotFoundError(
            f"Riwayat training tidak ditemukan: {history_path}. "
            "Jalankan `python src/train.py` terlebih dahulu."
        )

    with history_path.open("r", encoding="utf-8") as f:
        history = json.load(f)

    g_losses = history["generator_loss"]
    d_losses = history["discriminator_loss"]
    epochs = list(range(1, len(g_losses) + 1))

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(epochs, g_losses, label="Generator Loss", color="#1f77b4", linewidth=2.0)
    ax.plot(epochs, d_losses, label="Discriminator Loss", color="#d62728", linewidth=2.0)

    if checkpoint_epochs:
        for idx, ep in enumerate(checkpoint_epochs):
            if 1 <= ep <= len(epochs):
                ax.axvline(
                    x=ep,
                    color="#2ca02c" if idx == 0 else "#9467bd",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.85,
                    label=f"Checkpoint Epoch {ep}",
                )

    ax.set_title("Kurva Pelatihan cGAN: Generator Loss vs Discriminator Loss", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (BCE)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Kurva loss (300 DPI) disimpan ke: %s", output_path)
    return history


@torch.no_grad()
def generate_qualitative_grid(
    generator: Generator,
    clip_encoder: CLIPTextEncoder,
    prompts: list[str],
    samples_per_prompt: int,
    device: torch.device,
    output_path: Path,
    seed: int,
    title_suffix: str = "",
) -> None:
    """Menghasilkan grid citra uji kualitatif dari 4 prompt teks baru (300 DPI)."""
    generator.eval()
    text_embeds = clip_encoder.encode_text(prompts, device=device)

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    num_prompts = len(prompts)
    fig, axes = plt.subplots(
        num_prompts,
        samples_per_prompt,
        figsize=(samples_per_prompt * 2.6, num_prompts * 2.8),
    )

    if num_prompts == 1:
        axes = [axes]

    for row_idx, prompt in enumerate(prompts):
        prompt_embed = text_embeds[row_idx].unsqueeze(0).repeat(samples_per_prompt, 1)
        noise = torch.randn(samples_per_prompt, NOISE_DIM, generator=rng, device=device)
        generated = generator(noise, prompt_embed)  # [K, 3, 64, 64] dalam [-1, 1]
        imgs_01 = ((generated.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu().permute(0, 2, 3, 1).numpy()

        for col_idx in range(samples_per_prompt):
            ax = axes[row_idx][col_idx] if samples_per_prompt > 1 else axes[row_idx]
            ax.imshow(imgs_01[col_idx])
            ax.axis("off")
            if col_idx == 0:
                ax.set_title(prompt, fontsize=8.0, loc="left", pad=6)

    main_title = "Uji Kualitatif Text-to-Image cGAN pada 4 Prompt Baru"
    if title_suffix:
        main_title = f"{main_title} ({title_suffix})"

    fig.suptitle(main_title, fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Hasil uji kualitatif (300 DPI) disimpan ke: %s", output_path)


@torch.no_grad()
def compute_fid_score(
    generator: Generator,
    clip_encoder: CLIPTextEncoder,
    csv_path: Path,
    device: torch.device,
    num_samples: int,
    batch_size: int,
    seed: int,
) -> tuple[float, int]:
    """Menghitung skor Fréchet Inception Distance (feature=2048) real vs generated."""
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as exc:
        raise ImportError(
            "Gagal mengimpor FrechetInceptionDistance dari torchmetrics. "
            "Instal dependensi FID dengan: pip install torchmetrics[image] torch-fidelity"
        ) from exc

    if not csv_path.exists():
        raise FileNotFoundError(f"File CSV dataset tidak ditemukan: {csv_path}")

    df = pd.read_csv(csv_path)
    target_samples = max(FID_NUM_SAMPLES, num_samples)
    if len(df) < target_samples:
        logger.warning(
            "Jumlah data di CSV (%d) lebih sedikit dari target %d sampel FID; "
            "menggunakan seluruh %d sampel yang tersedia.",
            len(df),
            target_samples,
            len(df),
        )
        eval_df = df.reset_index(drop=True)
    else:
        eval_df = df.sample(n=target_samples, random_state=seed).reset_index(drop=True)

    dataset = SneakersCaptionDataset(
        csv_path=csv_path,
        transform=get_image_transform(),
        dataframe=eval_df,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    fid = FrechetInceptionDistance(feature=2048).to(device)
    generator.eval()

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    logger.info("Menghitung skor FID (feature=2048) pada %d sampel real vs generated...", len(dataset))
    for real_images, batch_captions in tqdm(dataloader, desc="Evaluasi Skor FID", unit="batch"):
        real_images = real_images.to(device, non_blocking=True)
        real_uint8 = denormalize_to_uint8(real_images)
        fid.update(real_uint8, real=True)

        text_embeds = clip_encoder.encode_text(list(batch_captions), device=device)
        noise = torch.randn(real_images.size(0), NOISE_DIM, generator=rng, device=device)
        fake_images = generator(noise, text_embeds)
        fake_uint8 = denormalize_to_uint8(fake_images)
        fid.update(fake_uint8, real=False)

    score = float(fid.compute().item())
    return score, len(dataset)


def evaluate_single_weights(
    weights_path: Path,
    clip_encoder: CLIPTextEncoder,
    csv_path: Path,
    device: torch.device,
    qualitative_path: Path,
    fid_samples: int,
    batch_size: int,
    samples_per_prompt: int,
    seed: int,
    title_suffix: str = "",
) -> tuple[float, int]:
    """Memuat satu bobot Generator lalu menghasilkan grid kualitatif dan skor FID."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Bobot Generator tidak ditemukan: {weights_path}")

    generator = Generator().to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    generator.load_state_dict(state_dict)
    generator.eval()

    generate_qualitative_grid(
        generator=generator,
        clip_encoder=clip_encoder,
        prompts=QUALITATIVE_PROMPTS,
        samples_per_prompt=samples_per_prompt,
        device=device,
        output_path=qualitative_path,
        seed=seed,
        title_suffix=title_suffix,
    )

    fid_score, evaluated_count = compute_fid_score(
        generator=generator,
        clip_encoder=clip_encoder,
        csv_path=csv_path,
        device=device,
        num_samples=fid_samples,
        batch_size=batch_size,
        seed=seed,
    )
    return fid_score, evaluated_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluasi cGAN + Transformer: Kurva Loss, Uji Kualitatif, dan Skor FID."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Direktori sumber bobot & tujuan artefak evaluasi (default: {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="*",
        default=[],
        help="Daftar epoch checkpoint untuk dibandingkan (mis. --checkpoints 80 150).",
    )
    parser.add_argument(
        "--fid-samples",
        type=int,
        default=FID_NUM_SAMPLES,
        help=f"Jumlah sampel untuk perhitungan FID (minimal {FID_NUM_SAMPLES}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Ukuran batch evaluasi FID (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--samples-per-prompt",
        type=int,
        default=4,
        help="Jumlah variasi citra yang dihasilkan per prompt uji kualitatif (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed evaluasi (default: {RANDOM_SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    set_seed(args.seed)

    output_dir = ensure_output_dir(args.output_dir)
    csv_path = output_dir / "sneakers_captions.csv"
    history_path = output_dir / "training_history.json"
    loss_plot_path = output_dir / "grafik_loss.png"
    qualitative_plot_path = output_dir / "hasil_generate.png"
    fid_report_path = output_dir / "fid_score.txt"
    fid_comparison_json = output_dir / "fid_comparison.json"

    device = get_device()
    checkpoint_epochs = sorted(set(args.checkpoints))

    # 1. Kurva Loss
    history = plot_loss_curve(
        history_path,
        loss_plot_path,
        checkpoint_epochs=checkpoint_epochs if checkpoint_epochs else None,
    )

    clip_encoder = CLIPTextEncoder().to(device)

    if checkpoint_epochs:
        comparison_rows: list[dict[str, object]] = []
        g_losses = history.get("generator_loss", [])
        d_losses = history.get("discriminator_loss", [])

        for ep in checkpoint_epochs:
            ckpt_weights = output_dir / f"generator_epoch_{ep}.pth"
            ckpt_qualitative = output_dir / f"hasil_generate_epoch_{ep}.png"
            fid_score, evaluated_count = evaluate_single_weights(
                weights_path=ckpt_weights,
                clip_encoder=clip_encoder,
                csv_path=csv_path,
                device=device,
                qualitative_path=ckpt_qualitative,
                fid_samples=args.fid_samples,
                batch_size=args.batch_size,
                samples_per_prompt=args.samples_per_prompt,
                seed=args.seed,
                title_suffix=f"Epoch {ep}",
            )
            ep_g = float(g_losses[ep - 1]) if 1 <= ep <= len(g_losses) else None
            ep_d = float(d_losses[ep - 1]) if 1 <= ep <= len(d_losses) else None
            comparison_rows.append(
                {
                    "epoch": ep,
                    "num_samples_train": history.get("num_samples"),
                    "fid_samples": evaluated_count,
                    "d_loss": ep_d,
                    "g_loss": ep_g,
                    "fid_score": fid_score,
                    "qualitative_image": str(ckpt_qualitative),
                    "weights_path": str(ckpt_weights),
                }
            )

        # Salin juga visualisasi checkpoint terakhir sebagai hasil_generate.png utama
        last_ep = checkpoint_epochs[-1]
        last_img_bytes = (output_dir / f"hasil_generate_epoch_{last_ep}.png").read_bytes()
        qualitative_plot_path.write_bytes(last_img_bytes)

        with fid_comparison_json.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "num_samples_train": history.get("num_samples"),
                    "checkpoints": comparison_rows,
                },
                f,
                indent=2,
            )

        lines = [
            "=" * 72,
            "HASIL EVALUASI KUANTITATIF MULTI-CHECKPOINT (FID, feature=2048)",
            "=" * 72,
            f"Jumlah Data Latih Bersih : {history.get('num_samples')}",
            f"Artefak Grafik Loss      : {loss_plot_path}",
            "-" * 72,
            f"{'Epoch':<8} | {'FID Sampel':<10} | {'D_Loss':<8} | {'G_Loss':<8} | {'Skor FID':<10}",
            "-" * 72,
        ]
        for row in comparison_rows:
            d_str = f"{row['d_loss']:.4f}" if row["d_loss"] is not None else "-"
            g_str = f"{row['g_loss']:.4f}" if row["g_loss"] is not None else "-"
            lines.append(
                f"{row['epoch']:<8} | {row['fid_samples']:<10} | {d_str:<8} | {g_str:<8} | {row['fid_score']:<10.4f}"
            )
        lines.append("=" * 72)
        report_text = "\n".join(lines)
    else:
        gen_weights = output_dir / "generator_sneakers.pth"
        fid_score, evaluated_count = evaluate_single_weights(
            weights_path=gen_weights,
            clip_encoder=clip_encoder,
            csv_path=csv_path,
            device=device,
            qualitative_path=qualitative_plot_path,
            fid_samples=args.fid_samples,
            batch_size=args.batch_size,
            samples_per_prompt=args.samples_per_prompt,
            seed=args.seed,
        )
        report_lines = [
            "=" * 60,
            "HASIL EVALUASI KUANTITATIF (FRÉCHET INCEPTION DISTANCE)",
            "=" * 60,
            f"Jumlah Sampel (Real vs Generated) : {evaluated_count}",
            "Dimensi Fitur InceptionV3         : 2048",
            f"Skor FID                          : {fid_score:.4f}",
            f"Artefak Grafik Loss               : {loss_plot_path}",
            f"Artefak Uji Kualitatif            : {qualitative_plot_path}",
            "=" * 60,
        ]
        report_text = "\n".join(report_lines)

    print("\n" + report_text + "\n")
    fid_report_path.write_text(report_text + "\n", encoding="utf-8")
    logger.info("Laporan skor FID disimpan ke: %s", fid_report_path)


if __name__ == "__main__":
    main()
