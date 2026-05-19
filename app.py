"""Skin Problem Detector — Streamlit web app."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from model.classifier import CLASS_NAMES, StubClassifier, predict_proba
from rag.retriever import KnowledgeBase, format_suggestions


KB_PATH = Path(__file__).parent / "rag" / "knowledge_base.json"
MODEL_PATH = Path(__file__).parent / "model" / "skin_classifier.keras"


@st.cache_resource
def load_model_and_kb():
    """Load the Keras classifier (or stub) and the knowledge base once."""
    kb = KnowledgeBase(KB_PATH)

    if MODEL_PATH.exists():
        from tensorflow import keras
        model = keras.models.load_model(MODEL_PATH)
        is_stub = False
    else:
        model = StubClassifier()
        is_stub = True

    return model, kb, is_stub


def pretty_class_name(cls: str) -> str:
    return cls.replace("_", " ").title()


def main() -> None:
    st.set_page_config(page_title="Skin Problem Detector", page_icon="🩺")
    st.title("Skin Problem Detector")
    st.caption("Educational tool. Not a diagnosis. Always consult a dermatologist.")

    model, kb, is_stub = load_model_and_kb()
    if is_stub:
        st.warning(
            "Running with a stub classifier (no trained model found at "
            f"`{MODEL_PATH.relative_to(Path(__file__).parent)}`). "
            "Predictions will be uniform. See README to train your own."
        )

    uploaded = st.file_uploader(
        "Upload a clear, well-lit photo of the affected area:",
        type=["jpg", "jpeg", "png"],
    )
    symptom_note = st.text_area(
        "Briefly describe what you're noticing (optional)",
        placeholder="e.g. dry itchy patches around my eyes that flare up in winter",
        height=80,
    )

    if not uploaded:
        st.info("Upload an image to get started.")
        return

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)

    img_array = np.array(image)

    if hasattr(model, "predict") and not isinstance(model, StubClassifier):
        probs = predict_proba(model, img_array)
    else:
        # Stub path — probs come straight back as a uniform distribution.
        probs = model.predict(np.expand_dims(np.zeros((224, 224, 3)), 0))[0]

    top_idx = int(np.argmax(probs))
    top_class = CLASS_NAMES[top_idx]
    top_conf = float(probs[top_idx])

    st.subheader("Prediction")
    st.markdown(
        f"**{pretty_class_name(top_class)}** &nbsp;·&nbsp; "
        f"confidence: `{top_conf:.0%}`"
    )

    # Show top-3 for transparency.
    top3 = np.argsort(-probs)[:3]
    with st.expander("Top 3 candidates"):
        for i in top3:
            st.write(f"- {pretty_class_name(CLASS_NAMES[i])}: `{float(probs[i]):.0%}`")

    # RAG suggestions, ranked against the user's free-text symptom note.
    passages = kb.retrieve(top_class, symptom_note=symptom_note, top_k=4)
    st.subheader("Suggestions")
    st.markdown(format_suggestions(passages))

    if top_conf < 0.4:
        st.warning(
            "The model is not very confident. Out-of-distribution photos "
            "(unusual lighting, mixed conditions, or conditions outside our 7 classes) "
            "can be misclassified. Treat this output with caution."
        )


if __name__ == "__main__":
    main()
