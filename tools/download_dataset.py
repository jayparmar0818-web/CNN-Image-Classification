"""Optional faster official TensorFlow mirror; Keras still loads the dataset.

Run only after authorizing the dataset download. The exact Keras SHA256 is
verified before moving the archive into its expected project-local cache.
"""
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import requests

def main():
    directory = config.ROOT / "data" / "keras" / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "cifar-10-batches-py-target_archive"
    temporary = directory / "mirror-download.part"
    digest = hashlib.sha256()
    with requests.get("https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz", stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
    expected = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
    if digest.hexdigest() != expected:
        raise ValueError(f"Archive SHA256 mismatch: {digest.hexdigest()}")
    temporary.replace(target)
    print(f"Verified official CIFAR-10 archive: {target}; sha256={digest.hexdigest()}")

if __name__ == "__main__":
    main()
