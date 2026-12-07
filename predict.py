"""Reusable and command-line inference on JPEG/PNG images."""
import argparse
import json
import time
from pathlib import Path
import config
import numpy as np
from src.preprocessing import preprocess_image

def load_model(path: str | Path = config.BEST_MODEL):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model missing: {path}. Run python train.py --epochs 40 first.")
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)

def predict_image(image, model=None, model_path: str | Path = config.BEST_MODEL) -> dict:
    model = load_model(model_path) if model is None else model
    pixels = preprocess_image(image)
    start = time.perf_counter()
    probabilities = np.asarray(model(pixels, training=False))[0]
    duration = time.perf_counter() - start
    if probabilities.shape != (10,) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-4):
        raise ValueError("Model output must contain ten valid Softmax probabilities.")
    order = np.argsort(-probabilities)
    return {"predicted_class": config.CLASSES[int(order[0])], "confidence": float(probabilities[order[0]]),
            "probabilities": dict(zip(config.CLASSES, probabilities.astype(float).tolist())),
            "top_three": [{"class": config.CLASSES[int(i)], "probability": float(probabilities[i])} for i in order[:3]],
            "inference_seconds": duration}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", default=config.BEST_MODEL, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(predict_image(args.image, model_path=args.model), indent=2))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")

if __name__ == "__main__":
    main()
