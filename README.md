# Health Data ML: Disease Prediction

Machine learning on clinical data: predicting **breast cancer malignancy** and **heart disease** from patient features, plus an exploratory analysis of the **Pima diabetes** dataset. The project covers the full beginner-to-intermediate ML workflow: data cleaning, outlier analysis, exploratory data analysis (EDA), feature encoding, model training, and evaluation with medically relevant metrics.

**Tech stack:** Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter

---

## Projects

| Notebook | Task | Data | Model |
|---|---|---|---|
| `notebooks/01_breast_cancer.ipynb` | Classify tumors as benign or malignant | 213 rows, 205 after cleaning | Decision Tree |
| `notebooks/02_heart_disease.ipynb` | Predict presence of heart disease | 270 rows, 14 columns | Decision Tree |
| `notebooks/03_diabetes_eda.ipynb` | Exploratory analysis of diabetes risk factors | 768 rows, 9 columns | EDA only |

---

## 1. Breast cancer classification

**Goal:** predict `Diagnosis Result` (Benign or Malignant).

**Data cleaning**
- Removed 8 rows containing invalid `#` placeholder values (213 to 205 rows; 116 benign, 89 malignant).
- IQR-based outlier detection with boxplots for all numeric columns.

**EDA:** class balance, age distribution by diagnosis, tumor size by diagnosis, invasive nodes by metastasis status, cases per year, breast quadrant vs. diagnosis, and a correlation heatmap. Malignant cases are more common in the upper-outer quadrant, and 2019 and 2020 show different benign/malignant mixes.

**Modeling**
- Features: Tumor Size, Inv-Nodes, Metastasis, History, Breast Quadrant (label-encoded).
- Decision Tree classifier, 80/20 train/test split (`random_state=42`).

**Results (held-out test set, n = 41)**

| Metric | Value |
|---|---|
| Accuracy | 87.8% |
| Precision | 100% |
| Recall (malignant) | 72.2% |
| F1 | 83.9% |

Confusion matrix (rows = actual, columns = predicted):

|  | Pred. Benign | Pred. Malignant |
|---|---|---|
| **Actual Benign** | 23 | 0 |
| **Actual Malignant** | 5 | 13 |

The model produced no false alarms but **missed 5 of 18 malignant cases**. In a medical setting, recall on the positive class is the metric that matters most, so this model is not good enough for real use. Improving recall is the main next step.

---

## 2. Heart disease prediction

**Goal:** predict `Heart Disease` (Presence vs. Absence; 120 positive, 150 negative).

**Modeling**
- Features: Cholesterol, BP, Sex, ST depression.
- Decision Tree classifier, 80/20 split (`random_state=42`).

**Results (held-out test set, n = 54)**

| Metric | Value |
|---|---|
| Accuracy | 66.7% |
| Precision | 56.0% |
| Recall | 66.7% |
| F1 | 60.9% |

Confusion matrix: 22 true negatives, 11 false positives, 7 false negatives, 14 true positives.

Performance is modest. Only 4 of the 13 available features are used, and a single unpruned tree overfits easily on a dataset this small. This notebook is a baseline to improve on, not a finished model.

---

## 3. Diabetes exploratory analysis

Analysis of the 768-patient Pima diabetes dataset (500 non-diabetic, 268 diabetic).

- Checked for missing values and duplicates.
- Found that **zeros are used as hidden missing values** in several columns: Insulin (374 rows), SkinThickness (227), BloodPressure (35), BMI (11), Glucose (5).
- Visualized outcome balance, BMI vs. glucose, and glucose distribution.
- Includes small linear regression practice examples on toy data.

No classifier is trained here yet (see Future work).

---

## Limitations

- **Small datasets** (205 to 768 rows) and small test sets, so metrics are noisy and should be read as indicative, not conclusive.
- **Single train/test split** and a single model type; no cross-validation or hyperparameter tuning yet.
- Heart disease model uses only a subset of features.
- Label encoding is used for categorical features, which implies an order that does not exist.
- These are educational models on public data and are **not** for clinical use.

## Future work

- [ ] Add 5-fold cross-validation and report mean and standard deviation of each metric
- [ ] Compare Logistic Regression, Random Forest and Gradient Boosting against the Decision Tree
- [ ] Use all features with proper scaling and one-hot encoding in a scikit-learn `Pipeline`
- [ ] Tune the decision threshold and class weights to raise malignant-case recall
- [ ] Treat zeros in the diabetes data as missing values, impute them, and train a classifier
- [ ] Add ROC and precision-recall curves
- [ ] Wrap the best model in a small Streamlit app

---

## Repository structure

```
health-disease-prediction-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── breast-cancer-dataset.csv
│   ├── Heart_Disease_Prediction.csv
│   └── diabetes.csv
└── notebooks/
    ├── 01_breast_cancer.ipynb
    ├── 02_heart_disease.ipynb
    └── 03_diabetes_eda.ipynb
```

## How to run

```bash
git clone https://github.com/somavashistas/health-disease-prediction-ml.git
cd health-disease-prediction-ml
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open any notebook in `notebooks/` and run all cells. Data paths are relative (`../data/...`).

## Datasets

Public datasets used for learning purposes:
- Breast cancer: [add source link]
- Heart disease: [add source link]
- Pima Indians Diabetes: [add source link]

## Author

**Soma Vashista**: Integrated M.Tech (CSE, AI), VIT Bhopal
[LinkedIn](https://linkedin.com/in/soma-vashista) | [GitHub](https://github.com/somavashistas)
