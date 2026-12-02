"""Dataset dan transformasi preprocessing citra untuk cGAN sneakers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm

from src.config import IMAGE_SIZE

logger = logging.getLogger(__name__)


def get_image_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Transformasi standar: Resize 64x64 RGB dan normalisasi ke rentang [-1, 1]."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


class SneakersCaptionDataset(Dataset):
    """Dataset PyTorch yang memasangkan citra sepatu dengan embedding atau teks caption."""

    def __init__(
        self,
        csv_path: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        text_embeddings: torch.Tensor | None = None,
        dataframe: pd.DataFrame | None = None,
        preload_images: bool = False,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.transform = transform or get_image_transform(image_size=image_size)
        self.preload_images = preload_images
        self.image_size = image_size

        if dataframe is not None:
            df = dataframe.copy()
        else:
            if not self.csv_path.exists():
                raise FileNotFoundError(
                    f"File CSV caption tidak ditemukan: {self.csv_path}. "
                    "Jalankan src/prepare_data.py terlebih dahulu."
                )
            df = pd.read_csv(self.csv_path)

        required_cols = {"image_path", "caption"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Kolom wajib tidak ditemukan pada CSV ({sorted(missing_cols)})."
            )

        if text_embeddings is not None and len(text_embeddings) != len(df):
            raise ValueError(
                f"Jumlah text_embeddings ({len(text_embeddings)}) tidak sama dengan "
                f"jumlah baris dataset ({len(df)})."
            )

        # Validasi keberadaan file citra sambil menjaga keselarasan indeks embedding
        valid_indices: list[int] = []
        missing_count = 0
        for idx, img_path_str in enumerate(df["image_path"].astype(str)):
            if Path(img_path_str).is_file():
                valid_indices.append(idx)
            else:
                missing_count += 1

        if missing_count > 0:
            logger.warning(
                "Melewati %d baris karena file citra tidak ditemukan di disk.",
                missing_count,
            )

        if not valid_indices:
            raise ValueError(
                "Tidak ada file citra valid yang ditemukan pada dataset."
            )

        self.df = df.iloc[valid_indices].reset_index(drop=True)
        self.image_paths: list[str] = self.df["image_path"].astype(str).tolist()
        self.captions: list[str] = self.df["caption"].astype(str).tolist()
        self.text_embeddings: torch.Tensor | None = (
            text_embeddings[valid_indices] if text_embeddings is not None else None
        )

        self._cached_images_uint8: torch.Tensor | None = None
        if self.preload_images:
            resizer = transforms.Resize((self.image_size, self.image_size))
            to_uint8 = transforms.PILToTensor()
            cached_list: list[torch.Tensor] = []
            for img_path in tqdm(
                self.image_paths,
                desc="Preloading citra 64x64 ke RAM",
                unit="img",
            ):
                try:
                    with Image.open(img_path) as img:
                        rgb_img = img.convert("RGB")
                        cached_list.append(to_uint8(resizer(rgb_img)))
                except (OSError, UnidentifiedImageError) as exc:
                    raise RuntimeError(f"Gagal membaca citra '{img_path}': {exc}") from exc
            self._cached_images_uint8 = torch.stack(cached_list, dim=0)
            logger.info(
                "Berhasil preload %d citra ke RAM (%.2f MB).",
                len(self.image_paths),
                self._cached_images_uint8.nbytes / (1024**2),
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor | str]:
        if self._cached_images_uint8 is not None:
            image_tensor = self._cached_images_uint8[idx].float().div(127.5).sub(1.0)
        else:
            img_path = self.image_paths[idx]
            try:
                with Image.open(img_path) as img:
                    rgb_img = img.convert("RGB")
                    image_tensor = self.transform(rgb_img)
            except (OSError, UnidentifiedImageError) as exc:
                raise RuntimeError(f"Gagal membaca citra '{img_path}': {exc}") from exc

        if self.text_embeddings is not None:
            return image_tensor, self.text_embeddings[idx]
        return image_tensor, self.captions[idx]
