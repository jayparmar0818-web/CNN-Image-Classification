import io
import numpy as np
import pytest
from PIL import Image
from predict import predict_image, load_model
from src.model import build_model
from src.preprocessing import preprocess_image

@pytest.mark.parametrize("mode", ["RGB","L","RGBA"])
def test_image_modes(mode):
    image = Image.new(mode, (64,64))
    buffer = io.BytesIO()
    image.save(buffer,format="PNG")
    pixels = preprocess_image(buffer)
    assert pixels.shape == (1,32,32,3)

def test_invalid_and_corrupt_images(tmp_path):
    with pytest.raises(ValueError):
        preprocess_image(io.BytesIO(b""))
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        preprocess_image(corrupt)
    with pytest.raises(ValueError):
        preprocess_image(tmp_path / "missing.png")
    buffer = io.BytesIO()
    Image.new("RGB",(32,32)).save(buffer,format="BMP")
    with pytest.raises(ValueError,match="JPEG and PNG"):
        preprocess_image(buffer)

def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError,match="train.py"):
        load_model(tmp_path / "missing.keras")

def test_oversized_upload_rejected():
    with pytest.raises(ValueError, match="20 MiB"):
        preprocess_image(io.BytesIO(b"0" * (20 * 1024 * 1024 + 1)))

def test_prediction_format():
    result = predict_image(Image.new("RGB",(100,80)), model=build_model())
    assert len(result["probabilities"]) == 10
    assert len(result["top_three"]) == 3
    assert 0 <= result["confidence"] <= 1
    assert result["predicted_class"] == result["top_three"][0]["class"]
    assert result["inference_seconds"] > 0
    np.testing.assert_allclose(sum(result["probabilities"].values()),1,atol=1e-5)
