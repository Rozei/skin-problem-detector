# Skin Problem Detector

A Streamlit web app that takes a face / skin photo and returns:

1. A predicted **skin condition** (one of 7 classes) from a Keras CNN, with a confidence score.
2. **Tailored, RAG-grounded suggestions** — non-prescription guidance retrieved from a curated knowledge base, based on the predicted condition + the user's free-text symptom note.

> ⚠️ **Educational tool, not a medical device.** Predictions are not a substitute for a dermatologist.

Built as a final-year capstone exploring two questions:

- *Can a small CNN, trained on a modest curated dataset, get usable accuracy on 7 facial skin conditions running on consumer hardware?*
- *Does layering RAG over the classifier's output measurably improve the helpfulness of the suggestions vs. a static lookup table?*

## Conditions covered

- Acne / Rosacea
- Eczema (atopic dermatitis)
- Psoriasis (facial)
- Melasma / Hyperpigmentation
- Seborrheic Dermatitis
- Contact Dermatitis
- Vitiligo

## Architecture

```
                       ┌─────────────────────────┐
                       │   Streamlit (app.py)    │
                       └──────┬───────────┬──────┘
        image upload ─────────┘           └──── symptom note (free text)
                              │
                ┌─────────────▼─────────────┐
                │ Keras CNN classifier      │
                │ (MobileNetV2 transfer)    │
                └─────────────┬─────────────┘
                              │ predicted_class, confidence
                              │
                ┌─────────────▼─────────────┐         ┌─────────────────────┐
                │ Retriever (TF-IDF)        │ ◄──── │ knowledge_base.json   │
                │ over class-specific KB    │         │ (curated by hand)   │
                └─────────────┬─────────────┘         └─────────────────────┘
                              │
                              ▼
                   tailored OTC suggestions
                   + "see a doctor when..." flags
```

The classifier and the retriever are decoupled — you can swap the CNN for a stronger model, or replace the TF-IDF retriever with embeddings, without touching the other piece.

## Run it

You need Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Optional) if you have a trained model, place it at model/skin_classifier.keras
# Otherwise the app falls back to a stub that returns a uniform distribution
# so you can still see the UI and the RAG layer end-to-end.

streamlit run app.py
```

Open http://localhost:8501.

## Training your own classifier

The training script (`model/train.py`) expects a folder layout:

```
sample_data/
├── acne/
│   ├── img001.jpg
│   └── ...
├── eczema/
├── psoriasis/
├── melasma/
├── seborrheic_dermatitis/
├── contact_dermatitis/
└── vitiligo/
```

(Class names must match `model/classifier.py:CLASS_NAMES`.)

```bash
python -m model.train --data sample_data --epochs 15 --output model/skin_classifier.keras
```

The script uses `MobileNetV2` (pretrained on ImageNet) as a frozen feature extractor with a small dense head — appropriate for a small curated dataset where training a CNN from scratch overfits within a few epochs.

## Datasets used

- **Custom curation** of publicly licensed dermatology images. Class balance and skin-tone coverage are limitations — see *Limitations* below.
- The `sample_data/` directory in this repo holds a few placeholder images per class so the training script runs end-to-end on a fresh clone. They are **not** sufficient to learn anything useful.

## Limitations (read these)

- **Skin-tone bias.** Public dermatology datasets disproportionately feature lighter skin tones; predictions on darker skin may be less accurate. The Fitzpatrick 17k dataset partially mitigates this but coverage is still uneven.
- **Photographic conditions vary wildly.** Phone cameras, lighting and angle change appearance more than some conditions vary between each other.
- **7 classes is a small slice** of dermatology. Out-of-distribution presentations (allergic reactions, infections, etc.) will be confidently mis-classified into the closest of the 7.
- **The KB is small.** Around 200 lines of hand-written entries; not a substitute for clinical guidelines.
- **No personalisation.** History, medications, allergies are not collected.

If you ship something like this, **strongly** consider:

- Showing the top-3 with confidence rather than a single prediction.
- Surfacing "this looks unusual / out of distribution — see a doctor" when softmax entropy is high.
- A clear disclaimer + contact-a-doctor escalation.

## License

MIT.
