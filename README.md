# dl-network-intrusion-detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ayush-ojha-1/dl-network-intrusion-detection/blob/main/notebooks/01_preprocessing_and_audit.ipynb)

Semi-supervised deep learning for zero-day network intrusion detection on **CIC-IDS2017**. Trains a PyTorch Deep Denoising Autoencoder exclusively on benign traffic with leak-free preprocessing, dual in-domain and temporal-drift evaluation, percentile-based anomaly thresholding, and per-attack recall evaluation across unseen threat families.

## Dataset & Provenance
1. **CIC-IDS2017** (Canadian Institute for Cybersecurity, UNB)
   - **Kaggle Source:** [dhoogla/cicids2017](https://www.kaggle.com/datasets/dhoogla/cicids2017) (Usability: 10.00 / 10, CC BY-NC-SA 4.0)
   - **Raw directory:** `data/raw/` (ignored by git)
2. **CICIoMT2024** (Canadian Institute for Cybersecurity, UNB — 2024 Healthcare IoMT)
   - **Kaggle Source:** [aminamine/cic-iomt-dataset-2024](https://www.kaggle.com/datasets/aminamine/cic-iomt-dataset-2024) (Usability: 10.00 / 10, MIT)
   - **Raw directory:** `data/CIC IoMT/` (ignored by git)

## Project Structure
```text
dl-network-intrusion-detection/
├── docs/
│   └── Phase1_Problem_Statement_and_Dataset_Review.docx
├── notebooks/
│   └── 01_preprocessing_and_audit.ipynb
├── src/
│   └── data/
│       ├── preprocess.py       # CIC-IDS2017 cleaning, OHE Protocol, RobustScaler, dual splits
│       └── preprocess_iomt.py  # CICIoMT2024 chunked Benign-only preprocessing & splitting
├── tests/
│   ├── test_preprocess.py
│   └── test_preprocess_iomt.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart: Preprocessing & Tests
```bash
# Run unit tests
PYTHONPATH=. python tests/test_preprocess.py
PYTHONPATH=. python tests/test_preprocess_iomt.py

# Preprocess CIC-IDS2017 (in-domain & temporal splits)
PYTHONPATH=. python -m src.data.preprocess --raw-dir data/raw --out-dir data/processed

# Preprocess CICIoMT2024
PYTHONPATH=. python -m src.data.preprocess_iomt --iomt-dir "data/CIC IoMT" --out-dir data/processed/iomt
```

### Verified Local Preprocessing Summary
- **CIC-IDS2017:** `2,313,810` raw $\rightarrow$ `2,199,213` unique flows × `71` encoded features (`68` continuous + `3` one-hot `Protocol` cols; `114,597` duplicates & `8` constant cols removed)
  - **In-Domain Split:** `1,303,904` train Benign / `279,408` val Benign / `615,901` test (`279,409` Benign + `336,492` Attacks)
  - **Temporal Drift Split (Mon–Wed → Thu–Fri):** `1,009,026` train Benign / `178,064` val Benign / `809,217` test (`675,631` Benign + `133,586` Attacks)
- **CICIoMT2024:** `7,160,831` train rows streamed (`192,732` Benign) + `1,614,182` test rows (`721,916` duplicates & `4` constant cols removed) $\rightarrow$ `41` features
  - **Split:** `163,822` train Benign / `28,910` val Benign / `892,266` test (`37,607` Benign + `854,659` Attacks across 17 sub-types)
