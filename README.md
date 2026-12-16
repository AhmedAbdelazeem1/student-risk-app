# Student Early-Warning System
Data Mining (AIE323) final project, Project 3: Student Academic Performance & Risk Analysis

Live app: <[Streamlit link](https://student-risk-ew.streamlit.app/)>

## Goal
Predict a student's risk category (At risk / Average / Good) and final grade (G3)
before exam results exist, and group students by behaviour.
Risk estimates support teachers' decisions. They are not definitive judgements.

## Data
UCI Student Performance, Portuguese course (student-por.csv): 649 students, 33 columns.
Categories from final grade G3: At risk <10 (100), Average 10-13 (355), Good 14+ (194).
G1, G2 and G3 are never used as inputs, so the model can warn early.

## Methods
- Classification: Baseline, Logistic Regression, Random Forest, Gradient Boosting (+ tuned Random Forest)
- Regression: mean baseline, Ridge, Random Forest
- Clustering: K-Means (k=3, chosen with silhouette and interpretability)
- Preprocessing in a pipeline (split first, scaling/encoding fitted on training data only)

## Key results (test set)
| Model | Macro-F1 | At-risk recall |
|---|---|---|
| GradBoost | 0.56 | 0.30 |
| Tuned Random Forest (deployed) | 0.49 | 0.40 |
| Logistic Regression | 0.45 | 0.45 |
| Baseline | 0.24 | 0.00 |
Regression: best R2 = 0.08 (weak). Silhouette for k=3: 0.22 (weak separation).
We deploy the Random Forest because catching at-risk students (recall) matters most for an early warning.

## App features
Overview and group charts | Predict & What-if (real model re-predicts) |
Batch CSV scoring | Assistant (Gemini, answers only from results.json)

## Run locally
1. pip install -r requirements.txt
2. Create .streamlit/secrets.toml with: GEMINI_API_KEY = "your-key"
3. python -m streamlit run app.py

## Files
app.py | model_cls.joblib, model_reg.joblib, kmeans.joblib (scikit-learn 1.6.1)
results.json | student-por.csv | notebook/ (full workflow)

## Limitations
Small dataset; weak regression fit; at-risk recall is limited; self-reported habits.
See the report for limitations and future work.

## Team
1. Ahmed Abdelazeem Emam 201000359
2. Ahmed Mamdouh Ahmed 20100232
3. Amr Tamer Montaser 21100804 




