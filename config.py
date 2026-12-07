"""Project paths and reproducible defaults; all caches stay in the project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(ROOT / "data" / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("JUPYTER_CONFIG_DIR", str(ROOT / ".cache" / "jupyter" / "config"))
os.environ.setdefault("JUPYTER_DATA_DIR", str(ROOT / ".cache" / "jupyter" / "data"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(ROOT / ".cache" / "jupyter" / "runtime"))
os.environ.setdefault("IPYTHONDIR", str(ROOT / ".cache" / "ipython"))
SEED = 42
CLASSES = ("Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
BEST_MODEL = MODELS / "best_model.keras"

def ensure_directories() -> None:
    for directory in (MODELS, RESULTS, ROOT / "data", ROOT / ".cache"):
        directory.mkdir(parents=True, exist_ok=True)
