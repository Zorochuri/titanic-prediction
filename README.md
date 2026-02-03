# Titanic Prediction

A simple Titanic survival prediction project using classic machine learning techniques (Random Forest) and a Streamlit app for demo.

## Overview

- Loads training and test data from `train.csv` and `test.csv`
- Preprocesses data, trains a Random Forest model, and saves it with `joblib`
- Provides a Streamlit app in `app.py` to make predictions

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Quick start

1. Create a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

## Files

- `app.py` - Streamlit demo application
- `Project.py` / `Load_Data.py` - training and preprocessing scripts
- `train.csv`, `test.csv` - dataset files (Kaggle Titanic format)
- `submission.csv` - example submission

## Notes

- If you want pinned package versions, I can generate `requirements.txt` from your environment (`pip freeze`) or add versions manually.

---

*Generated on Feb 3, 2026.*
