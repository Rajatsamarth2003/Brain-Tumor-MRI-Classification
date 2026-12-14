
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from pathlib import Path


# ==========================================
# 1. Page configuration
# ==========================================

st.set_page_config(
    page_title="Brain MRI Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. Theme state
# ==========================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

dark_mode = st.session_state.dark_mode

if dark_mode:
    theme = {
        "background": "#0f172a",
        "card": "#1e293b",
        "text": "#f1f5f9",
        "muted": "#a8b5c7",
        "border": "#334155",
        "accent": "#2dd4bf",
        "button_text": "#0f172a",
        "button_secondary": "#1e293b",
        "button_secondary_text": "#e2e8f0",
        "button_secondary_hover": "#29384f",
        "header": "#172554",
        "upload": "#172033",
        "notice_bg": "#3b2f16",
        "notice_text": "#fde68a"
    }
else:
    theme = {
        "background": "#f4f7fb",
        "card": "#ffffff",
        "text": "#1e293b",
        "muted": "#64748b",
        "border": "#e1e8f0",
        "accent": "#0f766e",
        "button_text": "#ffffff",
        "button_secondary": "#ffffff",
        "button_secondary_text": "#334155",
        "button_secondary_hover": "#f1f5f9",
        "header": "#eaf4ff",
        "upload": "#f8fbff",
        "notice_bg": "#fff8e8",
        "notice_text": "#704f12"
    }


# ==========================================
# 3. Custom CSS
# ==========================================

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {theme["background"]};
        color: {theme["text"]};
    }}

    .block-container {{
        max-width: 1200px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }}

    h1, h2, h3, p, label {{
        color: {theme["text"]};
    }}

    .dashboard-header {{
        background: {theme["header"]};
        border: 1px solid {theme["border"]};
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 22px;
    }}

    .dashboard-title {{
        font-size: 30px;
        font-weight: 750;
        color: {theme["text"]};
        margin-bottom: 6px;
    }}

    .dashboard-subtitle {{
        color: {theme["muted"]};
        font-size: 15px;
        margin: 0;
    }}

    .section-card {{
        background: {theme["card"]};
        border: 1px solid {theme["border"]};
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 4px 16px rgba(25, 55, 90, 0.04);
    }}

    .section-label {{
        color: {theme["muted"]};
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }}

    .prediction-title {{
        color: {theme["accent"]};
        font-size: 27px;
        font-weight: 750;
        margin: 5px 0 12px 0;
    }}

    .metric-card {{
        background: {theme["card"]};
        border: 1px solid {theme["border"]};
        border-radius: 12px;
        padding: 18px;
        text-align: center;
    }}

    .metric-label {{
        color: {theme["muted"]};
        font-size: 13px;
    }}

    .metric-value {{
        color: {theme["accent"]};
        font-size: 27px;
        font-weight: 750;
    }}

    .footer-text {{
        text-align: center;
        color: {theme["muted"]};
        font-size: 12px;
        padding-top: 20px;
    }}

    div[data-testid="stFileUploader"] {{
        background: {theme["upload"]};
        border: 1px dashed {theme["border"]};
        border-radius: 12px;
        padding: 12px;
    }}

    div[data-testid="stFileUploader"] section {{
        background: transparent;
    }}

    div[data-testid="stFileUploader"] small {{
        color: {theme["muted"]};
    }}

    .stButton > button {{
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
        color: {theme["button_secondary_text"]} !important;
        background-color: {theme["button_secondary"]} !important;
        border: 1px solid {theme["border"]} !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
        transition: background-color 120ms ease, border-color 120ms ease,
            transform 120ms ease;
    }}

    .stButton > button[kind="primary"] {{
        color: {theme["button_text"]} !important;
        background-color: {theme["accent"]} !important;
        border-color: {theme["accent"]} !important;
    }}

    .stButton > button:not(:disabled):hover,
    div[data-testid="stDownloadButton"] button:hover,
    div[data-testid="stFileUploader"] button:hover,
    div[data-testid="stCameraInput"] button:hover {{
        background-color: {theme["button_secondary_hover"]} !important;
        border-color: {theme["accent"]} !important;
    }}

    .stButton > button[kind="primary"]:not(:disabled):hover,
    div[data-testid="stCameraInput"] button[kind="primary"]:hover {{
        background-color: {theme["accent"]} !important;
        filter: brightness(0.92);
    }}

    .stButton > button:focus-visible,
    div[data-testid="stDownloadButton"] button:focus-visible,
    div[data-testid="stFileUploader"] button:focus-visible,
    div[data-testid="stCameraInput"] button:focus-visible {{
        outline: 3px solid {theme["accent"]};
        outline-offset: 2px;
    }}

    div[data-testid="stDownloadButton"] button {{
        color: {theme["button_secondary_text"]} !important;
        background-color: {theme["button_secondary"]} !important;
        border: 1px solid {theme["border"]} !important;
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
    }}

    div[data-testid="stFileUploader"] button,
    div[data-testid="stCameraInput"] button {{
        color: {theme["button_secondary_text"]} !important;
        background-color: {theme["button_secondary"]} !important;
        border: 1px solid {theme["border"]} !important;
        border-radius: 8px;
        font-weight: 600;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
    }}

    .stButton > button:disabled {{
        opacity: 0.55;
        cursor: not-allowed;
        box-shadow: none;
    }}

    div[data-testid="stCameraInput"] button[kind="primary"] {{
        color: {theme["button_text"]} !important;
        background-color: {theme["accent"]} !important;
        border: 1px solid {theme["accent"]} !important;
    }}

    div[data-testid="stProgress"] {{
        margin-top: 6px;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 4. Top bar and theme toggle
# ==========================================

top_title, top_theme = st.columns(
    [5, 1],
    vertical_alignment="center"
)

with top_theme:
    st.caption("DISPLAY THEME")

    if st.button(
        "☀️ Light Mode" if dark_mode else "🌙 Dark Mode",
        use_container_width=True
    ):
        st.session_state.dark_mode = not dark_mode
        st.rerun()


# ==========================================
# 5. Header
# ==========================================

st.markdown(
    f"""
    <div class="dashboard-header">
        <div class="dashboard-title">
            🧠 Brain MRI Classification
        </div>
        <p class="dashboard-subtitle">
            Deep Learning Research Dashboard |
            Experimental MRI Image Classification
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 6. Model configuration
# ==========================================

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

IMAGE_SIZE = (224, 224)

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "efficientnetb0_fixed.keras"
)


# ==========================================
# 7. Load model
# ==========================================

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(str(model_path))


if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Please check "
        "models/efficientnetb0_fixed.keras."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error("Unable to load the trained model.")
    st.exception(error)
    st.stop()


# ==========================================
# 8. Upload and preview
# ==========================================

def clear_inputs():
    st.session_state.pop("mri_prediction", None)
    st.session_state.pop("mri_upload", None)
    st.session_state.pop("mri_camera", None)
    st.session_state.pop("mri_input_method", None)


upload_col, preview_col = st.columns(
    [1, 1.2],
    gap="large"
)

with upload_col:
    st.markdown(
        '<div class="section-label">SELECT IMAGE</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Choose an MRI image")

    input_method = st.radio(
        "Image source",
        ["Upload an image", "Take a picture (optional)"],
        horizontal=True,
        key="mri_input_method"
    )

    if input_method == "Upload an image":
        image_file = st.file_uploader(
            "Choose a JPG, JPEG or PNG image",
            type=["jpg", "jpeg", "png"],
            key="mri_upload"
        )
        image_caption = "Uploaded MRI image"
    else:
        image_file = st.camera_input(
            "Take a picture of an MRI image",
            key="mri_camera"
        )
        image_caption = "Captured MRI image"

    st.caption(
        "Upload an image or optionally use your camera. "
        "Camera access is only needed if you choose that option."
    )

    st.markdown(
        f"""
        <div class="section-card">
            <strong>Model information</strong><br><br>
            Architecture: EfficientNetB0<br>
            Output classes: 4<br>
            Test accuracy: 87.40% on this project's test set
        </div>
        """,
        unsafe_allow_html=True
    )


with preview_col:
    st.markdown(
        '<div class="section-label">IMAGE PREVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown("### MRI image preview")

    if image_file is not None:
        try:
            image = Image.open(image_file).convert("RGB")

            st.image(
                image,
                caption=image_caption,
                use_container_width=True
            )

        except Exception:
            st.error("Unable to read this image file.")
            st.stop()

    else:
        st.markdown(
            f"""
            <div class="section-card" style="
                min-height: 280px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                text-align: center;
                background: {theme["upload"]};
            ">
                <div style="font-size: 55px;">🧠</div>
                <h3>No image selected</h3>
                <p style="color: {theme["muted"]};">
                    Choose an image source to preview an MRI image here.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 9. Action buttons
# ==========================================

st.divider()

button_col, reset_col, spacer_col = st.columns(
    [1.2, 1, 3]
)

with button_col:
    classify_clicked = st.button(
        "🔍 Classify MRI",
        type="primary",
        use_container_width=True,
        disabled=image_file is None
    )

with reset_col:
    st.button(
        "↻ Clear / Reset",
        use_container_width=True,
        on_click=clear_inputs
    )


# ==========================================
# 10. Predict
# ==========================================

if classify_clicked and image_file is not None:
    try:
        image = Image.open(image_file).convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        with st.spinner("Processing MRI image..."):
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

        if len(predictions) != len(CLASS_NAMES):
            st.error("Unexpected model output.")
            st.stop()

        predicted_index = int(np.argmax(predictions))

        st.session_state["mri_prediction"] = {
            "predictions": predictions.tolist(),
            "predicted_index": predicted_index
        }

    except Exception as error:
        st.error("Prediction failed.")
        st.exception(error)


# ==========================================
# 11. Display results
# ==========================================

result = st.session_state.get("mri_prediction")

if result is not None:
    predictions = np.array(
        result["predictions"],
        dtype=float
    )

    predicted_index = result["predicted_index"]
    predicted_class = CLASS_NAMES[predicted_index]
    ranked_predictions = sorted(
        enumerate(predictions),
        key=lambda item: float(item[1]),
        reverse=True
    )
    top_score = float(predictions[predicted_index] * 100)
    second_class = CLASS_NAMES[ranked_predictions[1][0]]
    second_score = float(ranked_predictions[1][1] * 100)
    score_gap = top_score - second_score
    report_lines = [
        "Brain MRI Classification Report",
        "================================",
        "",
        f"Top predicted dataset category: {predicted_class.replace('_', ' ').title()}",
        f"Top model output score: {top_score:.2f}%",
        (
            f"Second-highest category: {second_class.replace('_', ' ').title()} "
            f"({second_score:.2f}%)"
        ),
        f"Difference between top two scores: {score_gap:.2f} percentage points",
        "",
        "Scores by category:",
    ]
    report_lines.extend(
        f"{rank}. {CLASS_NAMES[index].replace('_', ' ').title()}: "
        f"{float(score) * 100:.2f}%"
        for rank, (index, score) in enumerate(ranked_predictions, start=1)
    )
    report_lines.extend([
        "",
        "How to interpret this result:",
        (
            "These are model output scores for dataset labels. They are not "
            "calibrated probabilities or confirmed medical findings."
        ),
        (
            "The score difference is only a comparison between the model's "
            "top two outputs; it does not measure diagnostic certainty."
        ),
        (
            "This educational research application is not a medical diagnostic "
            "tool. Consult a qualified medical professional for health concerns."
        ),
    ])
    report_text = "\n".join(report_lines)

    st.markdown(
        '<div class="section-label">MODEL OUTPUT</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Classification report")

    result_col, score_col = st.columns([1.5, 1])

    with result_col:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-label">TOP PREDICTED DATASET CATEGORY</div>
                <div class="prediction-title">
                    {predicted_class.replace("_", " ").title()}
                </div>
                <p style="color: {theme["muted"]};">
                    The model assigned the highest output score to this
                    dataset label. This is not a confirmed medical finding.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with score_col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">TOP MODEL OUTPUT SCORE</div>
                <div class="metric-value">{top_score:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Score interpretation")
    st.write(
        f"The next-highest output is **{second_class.replace('_', ' ').title()}** "
        f"at **{second_score:.2f}%**. The top two model scores differ by "
        f"**{score_gap:.2f} percentage points**. This comparison describes the "
        "model's outputs only; it does not explain image features or establish "
        "diagnostic certainty."
    )

    st.markdown("### Ranked model output scores")

    st.caption(
        "Scores are model outputs, not calibrated probabilities of a "
        "medical diagnosis. The rank shows the model's relative ordering "
        "for this image."
    )

    for rank, (index, score_value) in enumerate(ranked_predictions, start=1):
        class_name = CLASS_NAMES[index]
        score = float(score_value)

        score_col, bar_col = st.columns([1, 3])

        with score_col:
            st.write(f"{rank}. {class_name.replace('_', ' ').title()}")

        with bar_col:
            st.progress(
                min(max(score, 0.0), 1.0),
                text=f"{score * 100:.2f}%"
            )

    with st.expander("Important notes about this report"):
        st.markdown(
            "- The categories are dataset labels, not confirmed medical findings.\n"
            "- A high score does not guarantee the prediction is correct, and "
            "a low score does not rule out a condition.\n"
            "- The model's test accuracy is an aggregate result on this "
            "project's test set; it is not the accuracy for this individual image.\n"
            "- This educational application is not a diagnostic tool. Consult "
            "a qualified medical professional for diagnosis or treatment."
        )

    st.download_button(
        "Download classification report",
        data=report_text,
        file_name="brain_mri_classification_report.txt",
        mime="text/plain",
        use_container_width=False
    )


# ==========================================
# 12. Footer
# ==========================================

st.divider()

st.markdown(
    f"""
    <div class="footer-text">
        Brain MRI Classification · Deep Learning Research Project<br>
        Experimental results only — not for clinical use.
    </div>
    """,
    unsafe_allow_html=True
)
