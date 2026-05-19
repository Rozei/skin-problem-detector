# Skin Problem Detector — architecture

## Two-stage pipeline

Image classification and treatment guidance are kept as **two separate, swappable stages**:

```
[image]   ─►  Keras CNN classifier  ─►  predicted condition + confidence
                                                │
[symptom note] ─────────────────────────────────┘
                                                ▼
                              TF-IDF retriever over class-specific KB
                                                │
                                                ▼
                                  Tailored OTC + lifestyle guidance
```

The advantage of decoupling: you can substantially upgrade either side without touching the other. A bigger CNN, an embedding-based retriever, or even an LLM-summarized output layer all slot in cleanly.

## Stage 1 — Classifier

**Architecture:** MobileNetV2 (ImageNet-pretrained, frozen) → GlobalAveragePooling → Dropout(0.2) → Dense(128, ReLU) → Dropout(0.2) → Dense(7, softmax).

**Why MobileNetV2:** small (~14M params), runs on CPU, well-supported. ResNet50 is heavier without a meaningful accuracy gain on a small curated dataset; EfficientNet-B0 is a good alternative if you want to swap.

**Why frozen-backbone transfer learning rather than training from scratch:** with a few thousand images per class, training a CNN end-to-end overfits within a couple of epochs. Freezing the backbone lets the small head learn class boundaries without destroying the pretrained low-level features.

**Augmentation:** horizontal flip, ±5° rotation, ±10% zoom, ±10% contrast. Conservative because aggressive augmentation can erase fine texture cues that distinguish, say, eczema from psoriasis.

**Training loop:** EarlyStopping on `val_accuracy` with patience 3, ReduceLROnPlateau on `val_loss`. Saved to `model/skin_classifier.keras`.

## Stage 2 — Retriever

**Knowledge base:** hand-curated JSON with four topics per condition: *what it is*, *OTC options*, *lifestyle*, *when to see a doctor*. ~7 conditions × 4 topics ≈ 28 short passages.

**Retriever:** TF-IDF over passage text, cosine-similarity ranking against the user's free-text symptom note, restricted to passages whose `condition` matches the classifier's prediction.

**Why TF-IDF and not embeddings:**
- Corpus is < 50 short paragraphs — TF-IDF is plenty.
- No model download, no GPU, no external API. Runs offline in 5 ms.
- Easy to swap later: `_vectorizer` could become a `SentenceTransformer.encode(...)` call without touching anything else.

**Fallback:** if the user supplies no symptom note, we return passages in a fixed canonical order — `what_it_is → otc_options → lifestyle → see_a_doctor` — so the UI degrades gracefully.

## Confidence and uncertainty

Two cheap signals are surfaced:

1. **Top-3 candidates.** Always shown in the expander. A medically reasonable presentation rather than committing to a single class with no recourse.
2. **Low-confidence warning.** If `top_conf < 0.4`, the UI nudges the user toward a doctor. The threshold is deliberately conservative because softmax confidence is a poor uncertainty estimate on its own — a real version would augment with predictive entropy or MC-Dropout.

## What's deliberately not here

- **No LLM rewriting.** The retrieved KB passages are shown verbatim. An LLM step ("rewrite this for a 12-year-old") would be a clean optional layer at the end of the pipeline.
- **No personalisation.** No history, no medications, no skin-tone metadata. A real version should at least record Fitzpatrick type and age range.
- **No telemetry / opt-in dataset growth.** Real apps would (with consent) log misclassifications to grow the training set.
- **No multi-image input.** Each prediction is one image. Multi-angle aggregation would help on tricky conditions.
