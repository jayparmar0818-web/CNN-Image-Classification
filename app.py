"""Streamlit analytics dashboard for genuine CIFAR-10 experiment artifacts."""
import json
from pathlib import Path
import config
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from predict import load_model, predict_image
from src.preprocessing import load_image, preprocess_image

st.set_page_config(page_title="VisionLab · CIFAR-10", page_icon="◈", layout="wide")
st.markdown("""<style>
.stApp {background: #f5f7fb; color: #17243b;}
.block-container {padding-top: 2.5rem; max-width: 1400px;}
[data-testid="stMetric"] {background: white; border: 1px solid #dce3ed; padding: 1.2rem; border-radius: 12px;}
[data-testid="stMetricValue"] {font-size: clamp(1.1rem, 2.2vw, 2rem);}
[data-testid="stSidebar"] {background: #14243c;}
[data-testid="stSidebar"] * {color: #f0f5ff;}
h1,h2,h3 {letter-spacing: -.025em;}
.eyebrow {color: #156e80; font-weight: 700; letter-spacing: .15em; font-size: .8rem;}
</style>""", unsafe_allow_html=True)

PAGES = ["Overview", "Image Classifier", "Dataset Explorer", "Model Architecture", "Training Analytics", "Evaluation and Reports", "About the Project"]

def read_json(name):
    path = config.RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def figure(name, caption=None):
    path = config.RESULTS / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)

@st.cache_resource
def cached_model(path: str, modified: float):
    return load_model(path)

@st.cache_data(show_spinner="Loading cached CIFAR-10 images…")
def cached_data():
    from src.data_loader import load_data
    return load_data()

def model_instance():
    return cached_model(str(config.BEST_MODEL), config.BEST_MODEL.stat().st_mtime)

def unavailable(command):
    st.info("This artifact has not been generated yet. Run the command below from the project environment.")
    st.code(command, language="powershell")

def go_classifier():
    st.session_state.page = "Image Classifier"

with st.sidebar:
    st.title("◈ VisionLab")
    st.caption("CNN IMAGE CLASSIFICATION")
    page = st.radio("Workspace", PAGES, key="page")
    st.divider()
    st.caption("CIFAR-10 · Custom CNN\n\nTensorFlow / Keras\n\nReproducible seed 42")

metrics = read_json("metrics.json")
run = read_json("training_run.json")
if run.get("status") == "running" and (config.MODELS / "epoch_log.csv").exists():
    try:
        live_history = pd.read_csv(config.MODELS / "epoch_log.csv")
        run["completed_epochs"] = len(live_history)
    except pd.errors.EmptyDataError:
        pass
available = config.BEST_MODEL.exists()
st.markdown('<div class="eyebrow">COMPUTER VISION WORKSPACE</div>', unsafe_allow_html=True)
st.title(page)

if page == "Overview":
    st.write("A complete view of a custom convolutional network: explore its data, inspect training, and classify images across ten categories.")
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Dataset images", "Object classes", "Test accuracy", "Macro F1"],
        ["60,000", "10", f"{metrics['test_accuracy']:.1%}" if metrics else "Not evaluated", f"{metrics['macro_f1']:.3f}" if metrics else "Not evaluated"]):
        col.metric(label, value)
    st.subheader("Experiment status")
    a,b,c = st.columns(3)
    a.metric("Completed epochs", run.get("completed_epochs", "Not trained"))
    b.metric("Parameters", f"{run['parameter_count']:,}" if run else "Not measured")
    c.metric("Model", "Available" if available else "Awaiting training")
    st.write("**Training status:**", run.get("status", "Not started"))
    st.button("Open image classifier →", on_click=go_classifier, type="primary")
    if not available:
        unavailable("python train.py --epochs 40\npython evaluate.py")
    st.subheader("From pixels to predictions")
    st.graphviz_chart('digraph { rankdir=LR; node [shape=box style=rounded]; "32×32 RGB" -> "Normalize & augment" -> "3 convolution blocks" -> "Dense classifier" -> "10 probabilities"; }')
    figure("dataset_samples.png")

elif page == "Image Classifier":
    st.warning("This network recognizes only CIFAR-10's ten classes. External photographs and unfamiliar objects can produce confident errors. Confidence is a model-estimated probability, not a guarantee.")
    if not available:
        unavailable("python train.py --epochs 40")
    else:
        upload_key = st.session_state.get("upload_key", 0)
        uploaded = st.file_uploader("Drop a JPG or PNG image", type=["jpg", "jpeg", "png"], key=f"upload_{upload_key}")
        left, right = st.columns([1, 2])
        if left.button("Choose random test image"):
            try:
                images, labels = cached_data()["test"]
                index = np.random.default_rng().integers(len(images))
                st.session_state.sample = (images[index], int(labels[index]))
                st.session_state.pop("prediction", None)
                st.session_state.upload_key = upload_key + 1
                st.rerun()
            except Exception as error:
                st.error(f"Dataset unavailable: {error}")
        if right.button("Clear / reset"):
            for key in ("sample", "prediction"):
                st.session_state.pop(key, None)
            st.session_state.upload_key = upload_key + 1
            st.rerun()
        source = None
        actual = None
        if uploaded is not None:
            source = uploaded
        elif "sample" in st.session_state:
            sample, actual = st.session_state.sample
            source = Image.fromarray(sample)
        if source is not None:
            try:
                original = load_image(source)
                pixels = preprocess_image(original)
                import hashlib
                image_key = hashlib.sha256(original.tobytes() + str(original.size).encode()).hexdigest()
                if st.session_state.get("image_key") != image_key:
                    st.session_state.pop("prediction", None)
                    st.session_state.image_key = image_key
                a,b = st.columns(2)
                a.image(original, caption="Original image", width=320)
                b.image(pixels[0].astype("uint8"), caption="Model input · 32 × 32 RGB", width=256)
                if actual is not None:
                    st.write("**Actual class:**", config.CLASSES[actual])
                if st.button("Classify image", type="primary"):
                    with st.spinner("Running CNN inference…"):
                        st.session_state.prediction = predict_image(original, model=model_instance())
                if "prediction" in st.session_state:
                    result = st.session_state.prediction
                    a,b,c = st.columns(3)
                    a.metric("Predicted category", result["predicted_class"])
                    b.metric("Estimated probability", f"{result['confidence']:.1%}")
                    c.metric("Inference time", f"{result['inference_seconds'] * 1000:.1f} ms")
                    st.subheader("Top three predictions")
                    st.dataframe(pd.DataFrame(result["top_three"]), hide_index=True, use_container_width=True)
                    probabilities = pd.DataFrame({"Class": list(result["probabilities"]),
                                                  "Probability": list(result["probabilities"].values())})
                    st.bar_chart(probabilities, x="Class", y="Probability", horizontal=True, height=400)
            except (ValueError, OSError, FileNotFoundError) as error:
                st.error(str(error))
        else:
            st.info("Upload an image or choose a random official test example to begin.")

elif page == "Dataset Explorer":
    st.write("CIFAR-10 contains 60,000 labelled 32 × 32 colour images: 50,000 original training examples and 10,000 untouched test examples. A stratified seed-42 split reserves 5,000 training examples for validation.")
    info = read_json("dataset_info.json")
    if info:
        st.dataframe(pd.DataFrame({name: values["count"] for name, values in info["splits"].items()}, index=["Images"]).T, use_container_width=True)
        st.bar_chart(pd.DataFrame({name: values["class_distribution"] for name, values in info["splits"].items()}))
    selected = st.selectbox("Explore a category", config.CLASSES)
    if st.button("Load sample gallery"):
        try:
            images, labels = cached_data()["train"]
            indices = np.flatnonzero(labels == config.CLASSES.index(selected))[:20]
            cols = st.columns(5)
            for position, index in enumerate(indices):
                cols[position % 5].image(images[index], caption=selected, use_container_width=True)
        except Exception as error:
            st.error(f"Cannot load CIFAR-10: {error}")
    st.subheader("Training augmentation")
    st.write("Flipping, small rotations, zoom, translation and mild contrast changes expose plausible variations of each image. This reduces memorization. Random transforms are disabled for validation, testing and inference.")
    figure("data_augmentation.png")

elif page == "Model Architecture":
    st.write("A custom CNN learns visual features from raw RGB pixels, with no transfer learning or external classification service.")
    st.graphviz_chart('digraph { rankdir=TB; node [shape=box style=rounded]; Input [label="32×32×3 raw RGB → Rescaling 1/255"]; Aug [label="Training-only augmentation"]; B1 [label="Conv 32 → BN → ReLU → Pool → Dropout .15"]; B2 [label="Conv 64 → BN → ReLU → Pool → Dropout .20"]; B3 [label="Conv 128 → BN → ReLU → Pool → Dropout .25"]; Head [label="Flatten → Dense 256 ReLU → BN → Dropout .40"]; Output [label="Dense 10 → Softmax"]; Input -> Aug -> B1 -> B2 -> B3 -> Head -> Output; }')
    st.write("Convolutions learn local patterns. ReLU provides nonlinearity, pooling reduces spatial size, batch normalization stabilizes activations, and dropout plus L2 penalties reduce overfitting. Softmax produces ten class probabilities.")
    path = config.RESULTS / "model_summary.txt"
    if path.exists():
        st.code(path.read_text(encoding="utf-8"), language="text")
    if run:
        st.metric("Total parameters", f"{run['parameter_count']:,}")

elif page == "Training Analytics":
    history_path = config.RESULTS / "training_history.csv"
    if not history_path.exists():
        unavailable("python train.py --epochs 40")
    else:
        history = pd.read_csv(history_path)
        a,b,c,d = st.columns(4)
        a.metric("Completed epochs", run.get("completed_epochs", len(history)))
        b.metric("Best validation epoch", run.get("best_validation_epoch", "—"))
        c.metric("Duration", f"{run.get('duration_seconds', 0) / 60:.1f} min")
        d.metric("Early stopping", "Triggered" if run.get("early_stopped") else "Not triggered")
        st.line_chart(history.set_index("epoch")[["accuracy", "val_accuracy"]])
        st.line_chart(history.set_index("epoch")[["loss", "val_loss"]])
        st.line_chart(history.set_index("epoch")[["learning_rate"]])
        gap = float(history.accuracy.iloc[-1] - history.val_accuracy.iloc[-1])
        st.write(f"Final training–validation accuracy gap: {gap:.1%}.")
        st.write("A gap above 10 percentage points suggests possible overfitting; inspect loss trends as well." if gap > .10 else "The final gap alone does not indicate a large overfitting problem. Training augmentation and dropout can make training accuracy lower than validation accuracy.")
        st.dataframe(history, hide_index=True, use_container_width=True)

elif page == "Evaluation and Reports":
    if not metrics:
        unavailable("python evaluate.py")
    else:
        cols = st.columns(3)
        for i, (key, value) in enumerate(metrics.items()):
            cols[i % 3].metric(key.replace("_", " ").title(), f"{value:.4f}" if isinstance(value, float) else value)
        st.dataframe(pd.read_csv(config.RESULTS / "classification_report.csv"), use_container_width=True)
        for name in ("confusion_matrix.png", "confusion_matrix_normalized.png", "per_class_performance.png", "correct_predictions.png", "incorrect_predictions.png"):
            figure(name)
        st.subheader("Download experiment reports")
        for path in sorted(config.RESULTS.iterdir()):
            if path.suffix in (".csv", ".json", ".txt", ".png"):
                st.download_button(path.name, path.read_bytes(), file_name=path.name, key=f"download_{path.name}")

else:
    st.write("This assignment implements a reproducible image classification workflow: stratified data preparation, augmentation, a three-block CNN, supervised training, held-out evaluation and interactive inference.")
    st.subheader("Technology")
    st.write("Python · TensorFlow / Keras · NumPy · Pandas · Scikit-learn · Matplotlib · Pillow · Streamlit · Pytest · Jupyter")
    st.subheader("Applications and limitations")
    st.write("Image classification supports sorting, visual inspection, cataloguing and research. This educational model is restricted to ten categories and very low-resolution images. It is unsuitable for safety-critical decisions. Future work could improve calibration, add out-of-distribution detection and compare validation-selected architectures.")
    st.subheader("Run the project")
    st.code("python train.py --epochs 40\npython evaluate.py\npython predict.py --image path/to/image.png\npython -m streamlit run app.py\npython -m pytest", language="powershell")
    st.markdown("[CIFAR-10 dataset and attribution](https://www.cs.toronto.edu/~kriz/cifar.html)")
