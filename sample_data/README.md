# Sample data

This directory is intentionally empty. The training script
(`model/train.py`) expects this layout:

```
sample_data/
├── acne/                     <- jpg/png images
├── eczema/
├── psoriasis/
├── melasma/
├── seborrheic_dermatitis/
├── contact_dermatitis/
└── vitiligo/
```

For real training you'll want a publicly licensed dermatology image set
(e.g. Fitzpatrick 17k, DermNet collections) curated to the 7 facial
classes above. Class balance and skin-tone coverage are critical — see
the README's "Limitations" section.
