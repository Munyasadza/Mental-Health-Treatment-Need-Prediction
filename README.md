# Mental-Health-Treatment-Need-Prediction
A machine learning pipeline that predicts whether a person should seek or receive mental health treatment based on survey responses — covering stress, coping, mood, social behaviour, and work interest. Built to help NGOs, employers, and campus wellness teams prioritise who gets a proactive check-in call when resources are limited.

🎯 Problem Statement

Mental health need consistently outpaces available care. In wellness programmes, campus counselling services, and NGO outreach, the question is rarely "does mental health support matter?"it's given limited counsellors and limited hours, who should we call first?"

Survey-based screening already exists (PHQ-9, GAD-7), but those instruments are diagnostic — they tell you *what someone has. This project asks a different question:

> Can a broad behavioural survey predict who is likely to need treatment, so human outreach can be prioritised before crisis point?

Goal: Build a calibrated classifier that scores every survey respondent and returns a triage band + recommended action, tuned for **recall on the treatment class because missing someone who needs help is worse than a false alarm.

📂 Dataset

File: `Mental Health Dataset.csv` — 292,364 survey responses** across corporate, student, and business populations in multiple countries.

| Column | Description |

| `Timestamp` | Survey submission timestamp (dropped from modelling) |
| `Gender` | Female / Male |
| `Country` | Country of respondent |
| `Occupation` | Corporate / Student / Business |
| `self_employed` | Yes / No / (missing) |
| `family_history` | Family history of mental illness |
| `treatment` | TARGET — has sought/received treatment (Yes / No) |
| `Days_Indoors` | Time spent indoors: "Go out every day" → "More than 2 months" |
| `Growing_Stress` | Has stress been growing? |
| `Changes_Habits` | Have habits changed? |
| `Mental_Health_History` | Personal mental health history |
| `Mood_Swings` | Low / Medium / High |
| `Coping_Struggles` | Struggling to cope? |
| `Work_Interest` | Still interested in work? |
| `Social_Weakness` | Withdrawn from social contact? |
| `mental_health_interview` | Willing to discuss in an interview? |
| `care_options` | Aware of care options? |

Class balance: 50.5% Yes / 49.5% No — nearly balanced, which is unusual for a health dataset and makes this a well-posed classification problem.

🛠️ Methodology

1. Feature Engineering
| Feature | Logic |

| `days_indoors_ord` | Ordinal encode: 0 (every day out) → 4 (>2 months indoors) |
| `mood_swings_ord` | Ordinal encode: Low=0, Medium=1, High=2 |
| `risk_composite` | Sum of Growing_Stress + Changes_Habits + Coping_Struggles (each binary) |
| `isolation_score` | days_indoors_ord + social weakness + no work interest |
| `family_history_bin` / `mh_history_bin` | Binary encodings |
| `chronic_vulnerability` | Sum of family history + personal history (0–2) |

2. Preprocessing (`ColumnTransformer` + `Pipeline`)
- **Numeric:** median imputation → standard scaling
- **Categorical:** most-frequent imputation → one-hot encoding
- Fully reproducible — no manual preprocessing at scoring time

3. Class Imbalance Handling
- **SMOTE** oversampling inside an `imblearn` Pipeline (training folds only — no leakage)
- `class_weight="balanced"` on Logistic Regression and Random Forest

4. Models Compared
| Model | Configuration |
|---|---|
| Logistic Regression | max_iter=2000, balanced class weights |
| **Random Forest** | 400 trees, `min_samples_leaf=3`, balanced subsample |
| Gradient Boosting | 300 estimators, lr=0.05, depth=3 |

5. Evaluation Strategy
- Stratified 80/20 train-test split (**233,891 / 58,473**)
- 5-fold stratified cross-validation
- **ROC-AUC**, **PR-AUC**, **Brier score**
- **Isotonic calibration** for actionable probabilities
- **Threshold tuning** to maximise F1 subject to recall ≥ 0.75
- **Permutation importance** for model-agnostic attribution

📊 Results

Test-set performance (58,473 held-out responses)
| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic Regression | 0.788 | 0.782 | 0.187 |
| **Random Forest** ⭐ | **0.836** | **0.832** | **0.163** |
| Gradient Boosting | 0.811 | 0.802 | 0.177 |

Cross-validation (5-fold ROC-AUC)
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.791 ± 0.003 |
| **Random Forest** ⭐ | **0.837 ± 0.001** |

Selected model: Random Forest — highest CV ROC-AUC and lowest Brier.

Calibration
Isotonic calibration improved Brier score from **0.163 → 0.156** — probabilities are now directly interpretable ("this person has a 73% chance of needing treatment").

Screening operating point (recall ≥ 0.75)
At calibrated threshold 0.406:
| Class | Precision | Recall | F1 |

| No treatment (0) | 0.824 | 0.678 | 0.744 |
| Treatment (1) | 0.731 | 0.858 | 0.789 |

The model catches 85.8% of people who need treatment** — exactly what a screening aid should do.
Top predictors (permutation importance)
1. `Coping_Struggles` — "struggling to cope = Yes" is the strongest single signal
2. `Mood_Swings` — monotonic gradient: High > Medium > Low
3. `Growing_Stress` — rising stress is an early behavioural marker
4. `risk_composite` — engineered score (stress + habit change + coping)
5. `isolation_score` — days indoors + social weakness + work disinterest
6. `chronic_vulnerability` — family + personal history combined
7. `Work_Interest` — disengagement from work is predictive
8. `Mental_Health_History` — prior personal history

These align with clinical literature on early behavioural warning signs — a key defensibility point for stakeholders.

🎯 Triage Worklist — Operational Layer

`score_mental_health_risk()` returns a **triage band + recommended action** per respondent:

| Triage band | Risk | Recommended action |
|---|---|---|
| **Critical** | ≥ 0.75 | Immediate counselling referral |
| **High** | 0.50–0.75 | Proactive check-in + screening call |
| **Moderate** | 0.25–0.50 | Monitor + share self-help resources |
| **Low** | < 0.25 | No action required |

Example output
```python
demo = X_test.head(10).copy()
print(score_mental_health_risk(demo)[
    ["risk_score", "triage_band", "recommended_action"]
].to_string(index=False))
