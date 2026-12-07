"""Exercise dashboard runtime and real control transitions."""
import pytest
from streamlit.testing.v1 import AppTest
from config import BEST_MODEL, ROOT

def test_all_dashboard_sections_and_navigation():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=90)
    assert not app.exception
    assert len(app.sidebar.radio[0].options) == 7
    next(button for button in app.button if "Open image classifier" in button.label).click().run(timeout=90)
    assert app.sidebar.radio[0].value == "Image Classifier"
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run(timeout=90)
        assert not app.exception, page

@pytest.mark.skipif(not BEST_MODEL.exists(), reason="A trained checkpoint is required")
def test_real_sample_prediction_and_reset():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=90)
    app.sidebar.radio[0].set_value("Image Classifier").run(timeout=90)
    next(button for button in app.button if button.label == "Choose random test image").click().run(timeout=90)
    assert not app.exception
    next(button for button in app.button if button.label == "Classify image").click().run(timeout=90)
    assert not app.exception
    assert len(app.session_state["prediction"]["probabilities"]) == 10
    next(button for button in app.button if button.label == "Clear / reset").click().run(timeout=90)
    assert not app.exception
    assert "prediction" not in app.session_state

@pytest.mark.skipif(not BEST_MODEL.exists(), reason="A trained checkpoint is required")
def test_uploaded_image_prediction_path(monkeypatch):
    """Supply a real Streamlit upload object at the browser-input boundary."""
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
    from streamlit.proto.Common_pb2 import FileURLs
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (80,60), "gray").save(buffer, format="PNG")
    upload = UploadedFile(UploadedFileRec("test-image", "sample.png", "image/png",
        buffer.getvalue()), FileURLs())
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=90)
    app.sidebar.radio[0].set_value("Image Classifier").run(timeout=90)
    assert not app.exception
    next(button for button in app.button if button.label == "Classify image").click().run(timeout=90)
    assert not app.exception
    assert 0 <= app.session_state["prediction"]["confidence"] <= 1
