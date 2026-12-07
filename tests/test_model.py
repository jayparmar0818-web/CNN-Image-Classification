import numpy as np
import tensorflow as tf
from src.model import build_model
from train import make_callbacks

def test_model_contract():
    model = build_model()
    assert model.input_shape == (None,32,32,3)
    assert model.output_shape == (None,10)
    assert sum(isinstance(layer, tf.keras.layers.Conv2D) for layer in model.layers) >= 3
    assert sum(isinstance(layer, tf.keras.layers.MaxPooling2D) for layer in model.layers) == 3
    pixels = np.full((2,32,32,3), 255, dtype=np.float32)
    probabilities = model(pixels, training=False).numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    normalization = tf.keras.Model(model.input, model.get_layer("normalize_once").output)
    np.testing.assert_allclose(normalization(pixels), 1)
    np.testing.assert_array_equal(model(pixels, training=False), model(pixels, training=False))

def test_serialization(tmp_path):
    model = build_model()
    pixels = np.ones((1,32,32,3), dtype=np.float32)
    model.save(tmp_path / "model.keras")
    restored = tf.keras.models.load_model(tmp_path / "model.keras")
    np.testing.assert_allclose(model(pixels, training=False), restored(pixels, training=False), atol=1e-7)

def test_early_stop_minimum(tmp_path):
    model = tf.keras.Sequential([tf.keras.Input((1,)),tf.keras.layers.Dense(1)])
    callback = next(c for c in make_callbacks(tmp_path) if isinstance(c,tf.keras.callbacks.EarlyStopping))
    callback.set_model(model)
    callback.on_train_begin()
    model.stop_training = False
    for epoch in range(30):
        callback.on_epoch_end(epoch, {"val_loss": 1.0 + epoch})
        if epoch < 9:
            assert not model.stop_training
        if model.stop_training:
            assert epoch + 1 >= 10
            break
    else:
        raise AssertionError("Early stopping never triggered")

def test_reject_short_final_run():
    import pytest
    from train import run_training
    with pytest.raises(ValueError, match="10 epochs"):
        run_training(epochs=9)
