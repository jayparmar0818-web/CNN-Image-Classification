import io
import numpy as np
import pytest
from config import CLASSES
from src.data_loader import split_indices
from src.preprocessing import validate_arrays, preprocess_image
from PIL import Image

def test_stratified_split_contract():
    labels = np.repeat(np.arange(10), 5000)
    train, validation = split_indices(labels)
    assert len(train) == 45000 and len(validation) == 5000
    assert not np.intersect1d(train, validation).size
    assert np.array_equal(train, split_indices(labels)[0])
    assert np.array_equal(np.bincount(labels[validation]), np.repeat(500, 10))
    assert len(CLASSES) == 10

def test_valid_arrays():
    validate_arrays(np.zeros((10,32,32,3), dtype=np.uint8), np.arange(10))

@pytest.mark.parametrize("shape,label", [((1,32,32,1),0), ((1,32,32,3),10), ((1,32,32,3),-1)])
def test_invalid_arrays(shape,label):
    with pytest.raises(ValueError):
        validate_arrays(np.zeros(shape), np.array([label]))

def test_preprocessing_preserves_raw_range():
    pixels = preprocess_image(Image.new("RGB", (100,100), "white"))
    assert pixels.shape == (1,32,32,3)
    assert pixels.dtype == np.float32
    assert pixels.min() == pixels.max() == 255

def test_official_data_when_cached():
    from pathlib import Path
    from config import ROOT
    if not any((ROOT / "data").rglob("data_batch_1")):
        pytest.skip("Official dataset has not been downloaded")
    from src.data_loader import load_data
    data = load_data()
    assert [len(data[key][0]) for key in ("train", "validation", "test")] == [45000,5000,10000]
    assert data["test"][0].shape == (10000,32,32,3)
