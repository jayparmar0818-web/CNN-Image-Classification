"""Validate raw pixels; normalization is performed once inside the model."""
from pathlib import Path
from typing import BinaryIO
import warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000

def validate_arrays(images: np.ndarray, labels: np.ndarray) -> None:
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or len(images) != len(labels):
        raise ValueError("Expected aligned images of shape (N, 32, 32, 3).")
    if not len(images) or not np.isfinite(images).all() or images.min() < 0 or images.max() > 255:
        raise ValueError("Images must contain finite raw pixels in [0,255].")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() > 9:
        raise ValueError("Labels must be integers in [0,9].")

def load_image(source: str | Path | BinaryIO | Image.Image) -> Image.Image:
    """Decode bounded PNG/JPEG images, including grayscale and transparency."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            if isinstance(source, Image.Image):
                image = source.copy()
            else:
                if isinstance(source, (str, Path)):
                    path = Path(source)
                    if not path.is_file():
                        raise ValueError(f"Image does not exist: {path}")
                    if path.stat().st_size > MAX_BYTES:
                        raise ValueError("Image exceeds the 20 MiB limit.")
                else:
                    source.seek(0, 2)
                    if source.tell() > MAX_BYTES:
                        raise ValueError("Image exceeds the 20 MiB limit.")
                    source.seek(0)
                image = Image.open(source)
                if image.format not in ("JPEG", "PNG"):
                    raise ValueError("Only JPEG and PNG images are supported.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds the 25 megapixel limit.")
            image = ImageOps.exif_transpose(image)
            image.load()
            if image.mode in ("RGBA", "LA", "P"):
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                image = Image.alpha_composite(background, rgba)
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("Image is invalid, corrupted, or too large.") from error

def preprocess_image(source: str | Path | BinaryIO | Image.Image) -> np.ndarray:
    """Return float32 raw RGB pixels (1,32,32,3), without normalization."""
    image = load_image(source).resize((32, 32), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32)[None, ...]
