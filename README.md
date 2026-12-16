# Student Early-Warning System (Data Mining, AIE323, Project 3)

Predicts a student's risk category (At risk / Average / Good) and final grade (G3)
from background and habit data (UCI Student Performance, Portuguese course, 649 students).
G1/G2/G3 are never used as inputs, so it can warn early.

Live app: <paste Streamlit link>

## Features
- Overview: dataset KPIs, model comparison, K-Means groups, top features
- Predict & What-if: real model re-predicts when sliders change
- Batch CSV: upload students, download predictions
- Assistant (Gemini): answers only from results.json

Risk estimates support teachers' decisions. They are not definitive judgements.

## Run locally
pip install -r requirements.txt
Create .streamlit/secrets.toml containing: GEMINI_API_KEY = "your-key"
python -m streamlit run app.py

## Files
app.py (app) | model_cls / model_reg / kmeans .joblib (trained in Colab, scikit-learn 1.6.1)
results.json (saved results) | student-por.csv (data)

## Team
<Ahmed Abdelazeem Emam 201000359 
 Ahmed Mamdouh Ahmed 20100232
 Amr Tamer Montaser 21100804 >
