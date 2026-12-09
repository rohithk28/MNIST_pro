import streamlit as st
import numpy as np
import cv2
import joblib
from PIL import Image
from skimage.feature import hog
from pathlib import Path

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="DigitVision | Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "handwritten_digit_svm.pkl"

# -------------------- Styling --------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0b1220 0%, #111c32 55%, #17243b 100%);
        color: #f4f7fb;
    }
    [data-testid="stSidebar"] {
        background: #0a1020;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    .hero {
        padding: 1.5rem 1.7rem;
        border: 1px solid rgba(148,163,184,.22);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(30,41,59,.95), rgba(20,35,61,.88));
        margin-bottom: 1.2rem;
    }
    .eyebrow {
        color: #7dd3fc;
        font-size: .78rem;
        letter-spacing: .16em;
        font-weight: 700;
        text-transform: uppercase;
    }
    .hero h1 { color: #f8fafc; margin: .35rem 0; font-size: 2.35rem; }
    .hero p { color: #cbd5e1; margin-bottom: 0; font-size: 1rem; }
    .panel {
        padding: 1.1rem 1.2rem;
        border-radius: 18px;
        border: 1px solid rgba(148,163,184,.2);
        background: rgba(15,23,42,.72);
    }
    .metric-label { color: #94a3b8; font-size: .85rem; }
    .metric-value { color: #f8fafc; font-size: 1.8rem; font-weight: 750; }
    .stButton > button {
        width: 100%;
        border: 0;
        border-radius: 12px;
        padding: .72rem 1rem;
        color: #07111f;
        font-weight: 750;
        background: linear-gradient(90deg, #67e8f9, #60a5fa);
    }
    .hint { color: #a8b5c8; font-size: .88rem; }
    div[data-testid="stFileUploader"] {
        border: 1px dashed rgba(125,211,252,.45);
        border-radius: 16px;
        padding: .7rem;
        background: rgba(15,23,42,.45);
    }
</style>
""", unsafe_allow_html=True)


# -------------------- Model loading --------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place handwritten_digit_svm.pkl in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


# -------------------- Image preprocessing --------------------
def prepare_image(uploaded_file):
    """Prepare an uploaded digit image using the same 28x28 + HOG setup."""
    pil_image = Image.open(uploaded_file).convert("L")
    image = np.array(pil_image)

    # Match the notebook's grayscale 28x28 image preparation.
    resized = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)

    hog_features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return resized, hog_features.reshape(1, -1)


# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("## ✍️ DigitVision")
    st.caption("Traditional Machine Learning · HOG + SVM")
    st.markdown("---")
    st.markdown("### How to use")
    st.markdown(
        "1. Upload an image containing **one digit**.\n"
        "2. Keep the digit clearly visible.\n"
        "3. Click **Recognize digit**.\n"
        "4. View the prediction and processed image."
    )
    st.markdown("---")
    st.markdown("### Model details")
    st.markdown("- Algorithm: RBF Support Vector Machine")
    st.markdown("- Feature extraction: HOG")
    st.markdown("- Input size: 28 × 28 pixels")
    st.markdown("- Classes: digits 0–9")
    st.markdown("---")
    st.caption("Use a close-cropped digit on a plain, contrasting background for best results.")


# -------------------- Main interface --------------------
st.markdown("""
<div class="hero">
    <div class="eyebrow">Handwritten digit classification</div>
    <h1>Turn handwriting into numbers.</h1>
    <p>Upload a handwritten digit and let the HOG + SVM model identify it.</p>
</div>
""", unsafe_allow_html=True)

try:
    classifier = load_model()
except Exception as error:
    st.error(f"Unable to load the model. {error}")
    st.info(
        "Check that handwritten_digit_svm.pkl is beside app.py and that "
        "the required package versions are installed."
    )
    st.stop()

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown("### 01 · Upload your image")
    uploaded_file = st.file_uploader(
        "Choose a PNG, JPG or JPEG image",
        type=["png", "jpg", "jpeg"],
        help="Upload one handwritten digit, preferably tightly framed."
    )

    if uploaded_file is not None:
        original = Image.open(uploaded_file).convert("RGB")
        st.image(original, caption="Uploaded image", use_container_width=True)

    recognize = st.button(
        "✦  Recognize digit",
        disabled=uploaded_file is None
    )

    st.markdown(
        '<p class="hint">Tip: avoid images containing multiple digits, heavy shadows, '
        'rotated writing, or a full page of text.</p>',
        unsafe_allow_html=True
    )

with right:
    st.markdown("### 02 · Recognition result")

    if recognize and uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            processed_image, feature_vector = prepare_image(uploaded_file)

            if feature_vector.shape[1] != classifier.n_features_in_:
                st.error(
                    f"Feature mismatch: model expects {classifier.n_features_in_} "
                    f"features, but preprocessing produced {feature_vector.shape[1]}."
                )
            else:
                prediction = classifier.predict(feature_vector)[0]

                confidence = None
                if hasattr(classifier, "decision_function"):
                    scores = classifier.decision_function(feature_vector)
                    if scores.ndim == 2 and scores.shape[1] > 1:
                        shifted = scores[0] - np.max(scores[0])
                        probabilities = np.exp(shifted) / np.exp(shifted).sum()
                        confidence = float(np.max(probabilities)) * 100

                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="metric-label">PREDICTED DIGIT</div>
                        <div style="font-size:5.5rem;line-height:1.2;font-weight:800;
                                    color:#67e8f9;text-align:center;">{prediction}</div>
                        <div style="text-align:center;color:#cbd5e1;">
                            Model prediction
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if confidence is not None:
                    st.metric("Relative decision score", f"{confidence:.1f}%")
                    st.caption(
                        "This is a normalized SVM decision score, not a calibrated "
                        "probability of correctness."
                    )

                st.markdown("#### Model input (28 × 28)")
                st.image(
                    processed_image,
                    clamp=True,
                    width=210,
                    caption="Grayscale image passed to HOG"
                )

                st.success(f"Recognition complete — predicted digit: {prediction}")
        except Exception as error:
            st.error(f"Could not process this image: {error}")

    elif uploaded_file is None:
        st.markdown(
            '<div class="panel"><div class="metric-label">WAITING FOR IMAGE</div>'
            '<div style="font-size:1.15rem;color:#e2e8f0;margin-top:.5rem;">'
            'Your prediction will appear here.</div>'
            '<p class="hint">Upload a single handwritten digit to get started.</p></div>',
            unsafe_allow_html=True
        )
    else:
        st.info("Click **Recognize digit** to run the model.")

st.markdown("---")
st.markdown(
    '<p class="hint" style="text-align:center;">DigitVision · Built with Streamlit, '
    'OpenCV, HOG features and scikit-learn SVM</p>',
    unsafe_allow_html=True
)
