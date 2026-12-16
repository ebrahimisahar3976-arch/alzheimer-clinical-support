# 🧠 Alzheimer's Detection Platform

An AI-powered web platform for early detection of Alzheimer's disease using machine learning.

## 🌐 Live Demo
👉 [Try the live app](https://YOUR-APP-URL.streamlit.app)

## ✨ Features

- Real-time Diagnosis: Enter patient data → instant prediction
- 3 ML Models: Logistic Regression, Random Forest, Gradient Boosting
- Analytics Dashboard: Explore dataset patterns and correlations
- Feature Importance: See which features drive predictions
- Modern UI: Clean, professional interface

## 🛠 Tech Stack

- Python 3.10+
- scikit-learn
- Streamlit
- Plotly
- pandas / numpy
- joblib

## 📊 Model Performance

| Model | Accuracy |
|---|---|
| Logistic Regression | 94.00% |
| Random Forest | 90.00% |
| Gradient Boosting | 89.75% |

## 🧬 Dataset

- 2,000 synthetic patient samples
- 20 clinical features
- Balanced classes (50/50)

## 🚀 Run Locally

`bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (generates .pkl files)
python train_model.py

# 3. Launch the web app
streamlit run app.py