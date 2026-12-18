# Heart Health Predictor 🩺

A Machine Learning web application built with **Python**, **Scikit-Learn**, and **Flask** to predict heart disease risk from clinical patient attributes.

**Live Demo:** https://heart-issue-predictor.onrender.com

## Features
- **Random Forest Pipeline** (`scikit-learn`) with automatic numeric imputation/scaling and categorical one-hot encoding
- Trained on the **Kaggle Heart Failure Prediction Dataset** (~90.2% test accuracy)
- Modern dark glassmorphism **Flask** web interface with interactive tooltips and prediction confidence bars
- Portable REST JSON endpoint (`POST /api/predict`)

## Tech Stack
- Python, Pandas, NumPy, Scikit-Learn, Joblib
- Flask, Gunicorn, HTML/CSS

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
python app.py
```

> *Educational project only — not intended for medical diagnosis.*