# Heart Disease Prediction using Machine Learning

A machine learning classification project developed in Google Colab to predict heart disease risk based on clinical and demographic patient records.

## Team Members
- **Faisal Mohammed Al-Qarni**
- **Khaled Abdullah Al-Qahtani**
- **Hassan Ahmed Almalki**

## Dataset Overview
- **Dataset:** Heart Failure Prediction Dataset (`heart.csv`)
- **Size:** 918 records and 11 features (`Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`)
- **Target Variable:** `HeartDisease` (`0` = Normal, `1` = Heart Disease)

## Methodology & Workflow
1. **Exploratory Data Analysis (EDA):** Examined class balance, feature correlations, and identified medically invalid zero values in `Cholesterol` and `RestingBP`.
2. **Preprocessing Pipeline:** Replaced invalid zeros with `NaN`, applied median imputation and `StandardScaler` to numerical features, and encoded categorical variables with `OneHotEncoder` inside a `scikit-learn` `Pipeline` to prevent data leakage.
3. **Train/Test Split:** Divided the dataset into 80% training and 20% testing using stratified sampling (`random_state=42`).
4. **Model Comparison:** Evaluated three classification algorithms using 5-Fold Stratified Cross-Validation and hold-out test metrics.

## Model Results
| Model | CV ROC-AUC | Test Accuracy | Precision | Recall | F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.9220 | 0.8859 | 0.8857 | 0.9118 | 0.8986 | 0.9329 |
| **Random Forest** | 0.9282 | 0.8859 | 0.8857 | 0.9118 | 0.8986 | 0.9286 |
| **XGBoost** | 0.9285 | 0.8750 | 0.8990 | 0.8725 | 0.8856 | 0.9167 |

## Key Takeaways
- **Logistic Regression** achieved the highest **Test ROC-AUC (0.9329)** and tied with **Random Forest** for the highest **Test Accuracy (88.59%)** and **Recall (91.18%)**, demonstrating strong generalization on structured clinical data without overfitting.
- High recall (`91.18%`) makes the model particularly effective at minimizing false negatives in medical screening scenarios.

## Repository Structure
- `heart_disease_prediction.ipynb` — Complete Google Colab notebook containing EDA, preprocessing, model training, evaluation plots, and sample inference.
- `heart.csv` — The dataset used in this project.
- `README.md` — Project documentation and results summary.
