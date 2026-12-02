"""Definisi arsitektur Text Encoder (CLIP), Generator, dan Discriminator cGAN."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from src.config import (
    CLIP_BATCH_SIZE,
    CLIP_EMBED_DIM,
    CLIP_MODEL_NAME,
    DISC_FEATURE_MAP,
    GEN_FEATURE_MAP,
    IMAGE_CHANNELS,
    NOISE_DIM,
    TEXT_PROJ_DIM,
)

logger = logging.getLogger(__name__)


def weights_init(module: nn.Module) -> None:
    """Inisialisasi bobot standar DCGAN untuk stabilitas konvergensi GAN."""
    classname = module.__class__.__name__
    if "Conv" in classname and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif "Linear" in classname:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


class CLIPTextEncoder(nn.Module):
    """Text encoder Transformer berbasis openai/clip-vit-base-patch32 (frozen)."""

    def __init__(self, model_name: str = CLIP_MODEL_NAME) -> None:
        super().__init__()
        logger.info("Memuat CLIP Text Encoder: %s", model_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(model_name)

        # Bekukan seluruh parameter Transformer
        for param in self.text_model.parameters():
            param.requires_grad = False
        self.text_model.eval()

    def train(self, mode: bool = True) -> CLIPTextEncoder:
        """Menjaga model CLIP selalu dalam mode eval meskipun .train() dipanggil."""
        super().train(mode)
        self.text_model.eval()
        return self

    @torch.no_grad()
    def encode_text(self, texts: list[str], device: torch.device) -> torch.Tensor:
        """Mengekstrak fitur pooler_output berdimensi [B, 512] dari daftar teks."""
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)

        outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.pooler_output.float()

    @torch.no_grad()
    def encode_all_captions(
        self,
        captions: list[str],
        device: torch.device,
        batch_size: int = CLIP_BATCH_SIZE,
    ) -> torch.Tensor:
        """Mengekstrak embedding CLIP seluruh caption secara batch ke tensor CPU."""
        all_embeddings: list[torch.Tensor] = []
        total_batches = (len(captions) + batch_size - 1) // batch_size

        for start in tqdm(
            range(0, len(captions), batch_size),
            total=total_batches,
            desc="Ekstraksi CLIP Embeddings",
            unit="batch",
        ):
            batch_texts = captions[start : start + batch_size]
            batch_emb = self.encode_text(batch_texts, device=device)
            all_embeddings.append(batch_emb.cpu())

        return torch.cat(all_embeddings, dim=0)


class Generator(nn.Module):
    """Generator cGAN: menggabungkan noise z (100) + proyeksi teks (128) -> citra 64x64."""

    def __init__(
        self,
        noise_dim: int = NOISE_DIM,
        clip_embed_dim: int = CLIP_EMBED_DIM,
        text_proj_dim: int = TEXT_PROJ_DIM,
        ngf: int = GEN_FEATURE_MAP,
        img_channels: int = IMAGE_CHANNELS,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.text_proj = nn.Sequential(
            nn.Linear(clip_embed_dim, text_proj_dim),
            nn.ReLU(inplace=True),
        )

        in_channels = noise_dim + text_proj_dim  # 100 + 128 = 228
        self.decoder = nn.Sequential(
            # Input: [B, 228, 1, 1] -> [B, ngf*8, 4, 4]
            nn.ConvTranspose2d(in_channels, ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(inplace=True),
            # [B, ngf*8, 4, 4] -> [B, ngf*4, 8, 8]
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
            # [B, ngf*4, 8, 8] -> [B, ngf*2, 16, 16]
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
            # [B, ngf*2, 16, 16] -> [B, ngf, 32, 32]
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
            # [B, ngf, 32, 32] -> [B, 3, 64, 64]
            nn.ConvTranspose2d(ngf, img_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor, text_embed: torch.Tensor) -> torch.Tensor:
        projected_text = self.text_proj(text_embed)
        combined = torch.cat([noise, projected_text], dim=1)
        latent = combined.unsqueeze(-1).unsqueeze(-1)
        return self.decoder(latent)


class Discriminator(nn.Module):
    """Discriminator cGAN: ekstraksi citra 64x64 + penggabungan spasial proyeksi teks 128."""

    def __init__(
        self,
        clip_embed_dim: int = CLIP_EMBED_DIM,
        text_proj_dim: int = TEXT_PROJ_DIM,
        ndf: int = DISC_FEATURE_MAP,
        img_channels: int = IMAGE_CHANNELS,
    ) -> None:
        super().__init__()
        self.text_proj_dim = text_proj_dim

        # Ekstraktor fitur citra: [B, 3, 64, 64] -> [B, ndf*8, 4, 4]
        self.image_encoder = nn.Sequential(
            # [B, 3, 64, 64] -> [B, ndf, 32, 32]
            nn.Conv2d(img_channels, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # [B, ndf, 32, 32] -> [B, ndf*2, 16, 16]
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # [B, ndf*2, 16, 16] -> [B, ndf*4, 8, 8]
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # [B, ndf*4, 8, 8] -> [B, ndf*8, 4, 4]
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Proyeksi embedding teks: [B, 512] -> [B, 128]
        self.text_proj = nn.Sequential(
            nn.Linear(clip_embed_dim, text_proj_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Penggabungan fitur citra (512) + fitur teks spasial (128) = 640 kanal pada grid 4x4
        self.classifier = nn.Sequential(
            nn.Conv2d(ndf * 8 + text_proj_dim, ndf * 8, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, images: torch.Tensor, text_embed: torch.Tensor) -> torch.Tensor:
        img_features = self.image_encoder(images)  # [B, 512, 4, 4]
        batch_size, _, height, width = img_features.shape

        projected_text = self.text_proj(text_embed)  # [B, 128]
        spatial_text = (
            projected_text.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(batch_size, self.text_proj_dim, height, width)
        )

        fused = torch.cat([img_features, spatial_text], dim=1)  # [B, 640, 4, 4]
        logits = self.classifier(fused)  # [B, 1, 1, 1]
        return logits.view(-1)
