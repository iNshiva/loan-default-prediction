# Loan Default Prediction
### Machine Learning | Logistic Regression · Random Forest · XGBoost

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-blue?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-blue?style=flat-square)
![plotly](https://img.shields.io/badge/plotly-5.0+-blue?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-green?style=flat-square)

---

## Overview

This project builds a machine learning pipeline to predict loan default risk using 149,999 real borrower records from the Kaggle "Give Me Some Credit" dataset. Three classification models are trained and compared, with full evaluation metrics, feature importance analysis, and an interactive dashboard presenting findings in business-friendly terms.

The central question: **which financial factors best predict whether a borrower will default — and how accurately can we identify high-risk borrowers before approving a loan?**

The analysis is framed around agricultural and rural lending in Southern Africa, where access to credit and default risk assessment are critical challenges for smallholder farmers and low-income households.

---

## Key Findings

- **XGBoost is the best model** with an AUC of 0.867 — meaning it correctly ranks a defaulter as higher risk than a non-defaulter 87% of the time
- **The model catches 75.8% of all actual defaulters** — out of 2,005 real defaulters in the test set, 1,519 were correctly identified
- **Late payment history is by far the strongest predictor** — accounting for 71% of the model's decision making
- **Credit utilization is the second most important factor** — borrowers maxing out their credit lines are under significant financial stress
- **Younger borrowers default more** — the under-25 age group has the highest default rate
- **Class imbalance is a real challenge** — only 6.7% of borrowers defaulted, requiring special handling during model training

---

## Project Structure

```
loan-default-prediction/
│
├── loan_default_prediction.py    # Main analysis script
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── cs-training.csv               # Dataset (149,999 borrower records)
│
└── visuals/
    ├── loan_default_dashboard.html   # Interactive tabbed dashboard
    └── feature_importance.png        # Feature importance chart
```

---

## Dataset

**Source:** [Give Me Some Credit — Kaggle](https://www.kaggle.com/datasets/brycecf/give-me-some-credit-dataset)

| Feature | Description |
|---|---|
| Credit Utilization | Ratio of revolving credit balance to credit limit |
| Age | Age of borrower |
| Late 30-59 Days | Number of times 30-59 days past due |
| Debt Ratio | Monthly debt payments divided by monthly income |
| Monthly Income | Monthly income in USD |
| Open Credit Lines | Number of open loans and credit lines |
| Late 90 Plus Days | Number of times 90+ days past due |
| Real Estate Loans | Number of mortgage and real estate loans |
| Late 60-89 Days | Number of times 60-89 days past due |
| Dependants | Number of dependants |

---

## Methodology

### Phase 1 — Data Exploration
- Loaded 150,000 borrower records
- Identified missing values in Monthly Income (19.8%) and Dependants (2.6%)
- Identified class imbalance — only 6.7% defaulted

### Phase 2 — Data Cleaning
- Dropped irrelevant row number column
- Filled missing values with median (robust to outliers in financial data)
- Capped late payment error codes (96/98) at 10
- Removed 1 borrower with age = 0
- Renamed all columns to readable names

### Phase 3 — Feature Engineering
Three new features created:

| New Feature | Formula | Rationale |
|---|---|---|
| Monthly Debt Payment | Debt Ratio × Monthly Income | Actual dollar amount paid in debt |
| Total Late Payments | Sum of all late payment columns | Single overall delinquency score |
| Income Per Dependant | Monthly Income / (Dependants + 1) | Financial pressure per household member |

### Phase 4 — Model Training
Three models trained on 119,999 rows (80/20 split):

| Model | AUC | F1 Score |
|---|---|---|
| Logistic Regression | 0.8238 | 0.3745 |
| Random Forest | 0.8666 | 0.3613 |
| **XGBoost** | **0.8670** | **0.3462** |

Class imbalance handled using `class_weight='balanced'` for Logistic Regression and Random Forest, and `scale_pos_weight` for XGBoost.

### Phase 5 — Model Evaluation
XGBoost confusion matrix on 30,000 test records:

| | Predicted No Default | Predicted Default |
|---|---|---|
| Actually No Default | 22,743 ✅ | 5,252 ❌ |
| Actually Defaulted | 486 ❌ | 1,519 ✅ |

- **Recall: 75.8%** — caught 3 out of 4 real defaulters
- **Precision: 22.4%** — expected given 6.7% base rate
- **AUC: 0.867** — strong result, industry standard is 0.75+

### Phase 6 — Feature Importance
Top drivers of loan default:
1. **Total Late Payments (71%)** — payment history is everything
2. **Credit Utilization (7.8%)** — maxing out credit signals financial stress
3. **Late 90 Plus Days (3.3%)** — severe delinquency is a major red flag

---

## Dashboard

The interactive dashboard (`visuals/loan_default_dashboard.html`) contains 6 tabs:

- **Model Comparison** — AUC and F1 scores for all 3 models
- **Confusion Matrix** — what the model got right and wrong
- **Feature Importance** — which factors drive default most
- **Default By Age** — default rate across age groups
- **Default By Late Payments** — how default rate rises with payment history
- **Key Insights** — business summary of all findings

---

## How To Run

### 1. Clone The Repository
```bash
git clone https://github.com/iNshiva/loan-default-prediction.git
cd loan-default-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download The Dataset
Download `cs-training.csv` from [Kaggle](https://www.kaggle.com/datasets/brycecf/give-me-some-credit-dataset) and place it in the project folder.

### 4. Run The Analysis
```bash
python loan_default_prediction.py
```

### 5. View The Dashboard
Open `visuals/loan_default_dashboard.html` in your browser.

---

## Limitations

- **Dataset is US-based** — income figures and credit behaviour reflect the US market, not Southern Africa directly
- **Class imbalance** — with only 6.7% defaulters, precision remains low despite strong recall
- **No temporal validation** — the model is not tested on future time periods which would be required in production
- **Feature engineering is simple** — more sophisticated features (payment trend, income volatility) could improve performance

---

## Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
matplotlib>=3.7
plotly>=5.0
```

---

## Skills Demonstrated

- End-to-end machine learning pipeline
- Data cleaning and missing value handling
- Feature engineering
- Handling class imbalance in classification
- Model training and comparison (Logistic Regression, Random Forest, XGBoost)
- Model evaluation — confusion matrix, AUC, precision, recall, F1
- Feature importance analysis
- Interactive dashboard development (Plotly HTML)
- Business interpretation of technical results

---

## Author

**Nshiva** · [GitHub](https://github.com/iNshiva)

*Part of a data analytics portfolio.*
*See also: [Maize Production Analysis](https://github.com/iNshiva) · [Food Price Inflation Analysis](https://github.com/iNshiva/food-price-inflation-eswatini) · [Retail Sales Analysis](https://github.com/iNshiva/retail-sales-analysis-eswatini)*