# dl-network-intrusion-detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ayush-ojha-1/dl-network-intrusion-detection/blob/main/notebooks/01_preprocessing_and_audit.ipynb)

Semi-supervised deep learning for zero-day network intrusion detection on **CIC-IDS2017**. Trains a PyTorch Deep Denoising Autoencoder exclusively on benign traffic with leak-free preprocessing, dual in-domain and temporal-drift evaluation, percentile-based anomaly thresholding, and per-attack recall evaluation across unseen threat families.

## Dataset & Provenance
- **Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick)
- **Kaggle Source:** [dhoogla/cicids2017](https://www.kaggle.com/datasets/dhoogla/cicids2017) (Usability: 10.00 / 10, CC BY-NC-SA 4.0)
- **Place raw `.parquet` files in:** `data/raw/` (ignored by git)

## Project Structure
```text
dl-network-intrusion-detection/
├── docs/
│   └── Phase1_Problem_Statement_and_Dataset_Review.docx
├── src/
│   └── data/
│       └── preprocess.py     # Leak-free cleaning, signed log1p, RobustScaler, dual splits
├── tests/
│   └── test_preprocess.py    # Unit tests for cleaning & zero-leakage splits
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart: Preprocessing & Tests
```bash
# Run unit tests
PYTHONPATH=. python tests/test_preprocess.py

# Run preprocessing + generate in-domain & temporal splits
PYTHONPATH=. python -m src.data.preprocess --raw-dir data/raw --out-dir data/processed
```

### Verified Local Preprocessing Summary
- **Raw:** 2,313,810 rows × 78 columns across 8 Parquet files
- **Cleaned:** 2,199,213 unique rows × 69 behavioral features (114,597 duplicates & 8 zero-variance columns removed; 5 negative-range columns clipped)
- **In-Domain Split:** `1,303,904` train Benign / `279,408` val Benign / `615,901` test (`279,409` Benign + `336,492` Attacks)
- **Temporal Drift Split (Mon–Wed → Thu–Fri):** `1,009,026` train Benign / `178,064` val Benign / `809,217` test (`675,631` Benign + `133,586` Attacks)
