import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, f1_score)
from xgboost import XGBClassifier

os.makedirs("visuals", exist_ok=True)

# ════════════════════════════════════════
# Phase 1 — Load And Explore Data
# ════════════════════════════════════════

print("════════════════════════════════════════")
print("Phase 1 — Load And Explore Data")
print("════════════════════════════════════════")

df = pd.read_csv("cs-training.csv")

print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())

print("\n── Data Types And Missing Values:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print(f"\nMissing value %:")
print((df.isnull().sum() / len(df) * 100).round(2))

print("\n── Target Variable Distribution:")
print(df['SeriousDlqin2yrs'].value_counts())
print(f"\nDefault rate: {df['SeriousDlqin2yrs'].mean()*100:.1f}%")

print("\n✅ Phase 1 done — Data Loaded!")

# ════════════════════════════════════════
# Phase 2 — Data Cleaning
# ════════════════════════════════════════

print("\n════════════════════════════════════════")
print("Phase 2 — Data Cleaning")
print("════════════════════════════════════════")

# Step 1 — Drop Useless Column
df = df.drop(columns=['Unnamed: 0'])
print("✅ Dropped row number column")

# Step 2 — Fill Missing Values With Median
monthly_income_median = df['MonthlyIncome'].median()
dependents_median     = df['NumberOfDependents'].median()

df['MonthlyIncome']      = df['MonthlyIncome'].fillna(monthly_income_median)
df['NumberOfDependents'] = df['NumberOfDependents'].fillna(dependents_median)

print(f"✅ Filled monthly income gaps with median: ${monthly_income_median:,.0f}")
print(f"✅ Filled dependants gaps with median: {dependents_median:.0f}")

# Step 3 — Fix Bad Data
# Values of 96 and 98 in late payment columns are error codes
# not real counts — we cap everything at 10
late_cols = [
    'NumberOfTime30-59DaysPastDueNotWorse',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate'
]
for col in late_cols:
    df[col] = df[col].clip(upper=10)
print("✅ Capped late payment error codes at 10")

# Remove rows where age = 0
df = df[df['age'] > 0]
print("✅ Removed age = 0 rows")

# Step 4 — Rename All Columns To Readable Names
df = df.rename(columns={
    'SeriousDlqin2yrs':                    'Defaulted',
    'RevolvingUtilizationOfUnsecuredLines': 'Credit Utilization',
    'age':                                 'Age',
    'NumberOfTime30-59DaysPastDueNotWorse': 'Late 30-59 Days',
    'DebtRatio':                           'Debt Ratio',
    'MonthlyIncome':                       'Monthly Income',
    'NumberOfOpenCreditLinesAndLoans':     'Open Credit Lines',
    'NumberOfTimes90DaysLate':             'Late 90 Plus Days',
    'NumberRealEstateLoansOrLines':        'Real Estate Loans',
    'NumberOfTime60-89DaysPastDueNotWorse':'Late 60-89 Days',
    'NumberOfDependents':                  'Dependants'
})
print("✅ Renamed all columns to readable names")

print(f"\nFinal shape: {df.shape}")
print(f"Missing values remaining: {df.isnull().sum().sum()}")
print("\n✅ Phase 2 done — Data Is Clean!")

# ════════════════════════════════════════
# Phase 3 — Feature Engineering
# ════════════════════════════════════════

print("\n════════════════════════════════════════")
print("Phase 3 — Feature Engineering")
print("════════════════════════════════════════")

# New Feature 1 — Monthly Debt Payment
df['Monthly Debt Payment'] = df['Debt Ratio'] * df['Monthly Income']
print("✅ Created Monthly Debt Payment = Debt Ratio x Monthly Income")

# New Feature 2 — Total Late Payments
df['Total Late Payments'] = (
    df['Late 30-59 Days'] +
    df['Late 60-89 Days'] +
    df['Late 90 Plus Days']
)
print("✅ Created Total Late Payments = sum of all late payment columns")

# New Feature 3 — Income Per Dependant
df['Income Per Dependant'] = df['Monthly Income'] / (df['Dependants'] + 1)
print("✅ Created Income Per Dependant = Monthly Income / (Dependants + 1)")

print("\n── New Features Summary:")
print(df[['Monthly Debt Payment', 'Total Late Payments',
          'Income Per Dependant']].describe().round(2))

print("\n✅ Phase 3 done — Feature Engineering Complete!")

# ════════════════════════════════════════
# Phase 4 — Model Training
# ════════════════════════════════════════

print("\n════════════════════════════════════════")
print("Phase 4 — Model Training")
print("════════════════════════════════════════")

# Step 1 — Define Features And Target
X = df.drop(columns=['Defaulted'])
y = df['Defaulted']

print(f"Features: {X.columns.tolist()}")
print(f"Target: Defaulted")
print(f"Total samples: {len(X)}")

# Step 2 — Split Data Into Training And Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set : {X_train.shape[0]} rows")
print(f"Testing set  : {X_test.shape[0]} rows")
print(f"Default rate in train: {y_train.mean()*100:.1f}%")
print(f"Default rate in test : {y_test.mean()*100:.1f}%")

# Step 3 — Scale Features For Logistic Regression
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("\n✅ Features scaled for Logistic Regression")

# Step 4 — Train Model 1: Logistic Regression
print("\n── Training Model 1: Logistic Regression...")
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]
lr_auc  = roc_auc_score(y_test, lr_prob)
lr_f1   = f1_score(y_test, lr_pred)
print(f"✅ Logistic Regression — AUC: {lr_auc:.4f} | F1: {lr_f1:.4f}")

# Step 5 — Train Model 2: Random Forest
print("\n── Training Model 2: Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_auc  = roc_auc_score(y_test, rf_prob)
rf_f1   = f1_score(y_test, rf_pred)
print(f"✅ Random Forest — AUC: {rf_auc:.4f} | F1: {rf_f1:.4f}")

# Step 6 — Train Model 3: XGBoost
print("\n── Training Model 3: XGBoost...")
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss',
    verbosity=0)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_prob = xgb.predict_proba(X_test)[:, 1]
xgb_auc  = roc_auc_score(y_test, xgb_prob)
xgb_f1   = f1_score(y_test, xgb_pred)
print(f"✅ XGBoost — AUC: {xgb_auc:.4f} | F1: {xgb_f1:.4f}")

# Step 7 — Model Comparison Summary
print("\n── Model Comparison Summary:")
print(f"{'Model':<25} {'AUC':>8} {'F1 Score':>10}")
print("─" * 45)
print(f"{'Logistic Regression':<25} {lr_auc:>8.4f} {lr_f1:>10.4f}")
print(f"{'Random Forest':<25} {rf_auc:>8.4f} {rf_f1:>10.4f}")
print(f"{'XGBoost':<25} {xgb_auc:>8.4f} {xgb_f1:>10.4f}")

print("\n✅ Phase 4 done — All Models Trained!")

# ════════════════════════════════════════
# Phase 5 — Model Evaluation
# ════════════════════════════════════════

print("\n════════════════════════════════════════")
print("Phase 5 — Model Evaluation")
print("════════════════════════════════════════")

# Confusion Matrix
print("\n── Confusion Matrix (XGBoost):")
cm = confusion_matrix(y_test, xgb_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\n   Predicted No Default | Predicted Default")
print(f"Actually No Default  :  {tn:>6}        |  {fp:>6}")
print(f"Actually Defaulted   :  {fn:>6}        |  {tp:>6}")

print(f"\n   True Negatives  (correctly said no default) : {tn}")
print(f"   False Positives (wrongly flagged as default) : {fp}")
print(f"   False Negatives (missed actual defaults)     : {fn}")
print(f"   True Positives  (correctly caught defaults)  : {tp}")

print("\n── Classification Report (XGBoost):")
print(classification_report(y_test, xgb_pred,
      target_names=['No Default', 'Default']))

precision = tp / (tp + fp)
recall    = tp / (tp + fn)
accuracy  = (tp + tn) / (tp + tn + fp + fn)

print("── Key Metrics Explained:")
print(f"   Accuracy  : {accuracy*100:.1f}% — overall correct predictions")
print(f"   Precision : {precision*100:.1f}% — of flagged defaulters, how many actually defaulted")
print(f"   Recall    : {recall*100:.1f}% — of actual defaulters, how many did we catch")
print(f"   AUC       : {xgb_auc:.4f} — overall ranking ability")

print("\n── Business Interpretation:")
print(f"   Out of {y_test.sum()} actual defaulters in the test set:")
print(f"   → Model caught    : {tp} ({tp/y_test.sum()*100:.1f}%)")
print(f"   → Model missed    : {fn} ({fn/y_test.sum()*100:.1f}%)")
print(f"   → False alarms    : {fp} good borrowers wrongly flagged")

print("\n✅ Phase 5 done — Model Evaluation Complete!")

# ════════════════════════════════════════
# Phase 6 — Feature Importance
# ════════════════════════════════════════

print("\n════════════════════════════════════════")
print("Phase 6 — Feature Importance")
print("════════════════════════════════════════")

importance_df = pd.DataFrame({
    'feature':    X.columns,
    'importance': xgb.feature_importances_
}).sort_values('importance', ascending=False)

print("\n── Feature Importance Ranking (XGBoost):")
print("─" * 55)
for _, row in importance_df.iterrows():
    bar = "█" * int(row['importance'] * 200)
    print(f"   {row['feature']:<30} {row['importance']:.4f}  {bar}")

top3 = importance_df.head(3)['feature'].tolist()
print("\n── Top 3 Default Risk Drivers:")
for i, feat in enumerate(top3, 1):
    score = importance_df[importance_df['feature'] == feat]['importance'].values[0]
    print(f"   {i}. {feat} (score: {score:.4f})")

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(importance_df['feature'],
        importance_df['importance'],
        color='steelblue')
ax.invert_yaxis()
ax.set_title('Feature Importance — Loan Default Prediction\n(XGBoost Model)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig('visuals/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ visuals/feature_importance.png saved!")
print("\n✅ Phase 6 done — Feature Importance Complete!")

# ════════════════════════════════════════
# Phase 7 — Interactive Dashboard
# ════════════════════════════════════════

print("\n════════════════════════════════════════")
print("Phase 7 — Interactive Dashboard")
print("════════════════════════════════════════")

# Tab 1: Model Comparison
tab1 = go.Figure()
models     = ['Logistic Regression', 'Random Forest', 'XGBoost']
auc_scores = [lr_auc, rf_auc, xgb_auc]
f1_scores  = [lr_f1,  rf_f1,  xgb_f1]

tab1.add_trace(go.Bar(
    name='AUC Score',
    x=models,
    y=auc_scores,
    marker_color='steelblue',
    hovertemplate='%{x}<br>AUC: %{y:.4f}<extra></extra>'
))
tab1.add_trace(go.Bar(
    name='F1 Score',
    x=models,
    y=f1_scores,
    marker_color='coral',
    hovertemplate='%{x}<br>F1: %{y:.4f}<extra></extra>'
))
tab1.update_layout(
    title='Model Comparison — AUC vs F1 Score',
    yaxis_title='Score',
    barmode='group',
    template='plotly_white',
    height=500)

# Tab 2: Confusion Matrix
tab2 = go.Figure()
tab2.add_trace(go.Heatmap(
    z=[[tn, fp], [fn, tp]],
    x=['Predicted No Default', 'Predicted Default'],
    y=['Actually No Default', 'Actually Defaulted'],
    colorscale='Blues',
    text=[[f'TN: {tn}', f'FP: {fp}'], [f'FN: {fn}', f'TP: {tp}']],
    texttemplate='%{text}',
    textfont=dict(size=16),
    hovertemplate='%{text}<extra></extra>'
))
tab2.update_layout(
    title='Confusion Matrix — XGBoost Model',
    template='plotly_white',
    height=500)

# Tab 3: Feature Importance
tab3 = go.Figure()
tab3.add_trace(go.Bar(
    x=importance_df['importance'],
    y=importance_df['feature'],
    orientation='h',
    marker_color='steelblue',
    hovertemplate='%{y}<br>Importance: %{x:.4f}<extra></extra>'
))
tab3.update_layout(
    title='Feature Importance — What Drives Loan Default?',
    xaxis_title='Importance Score',
    template='plotly_white',
    height=500)

# Tab 4: Default Rate By Age Group
df['Age Group'] = pd.cut(df['Age'],
    bins=[0, 25, 35, 45, 55, 65, 120],
    labels=['Under 25', '25-34', '35-44', '45-54', '55-64', '65+'])
age_default = df.groupby('Age Group', observed=True)['Defaulted'].mean() * 100

tab4 = go.Figure()
tab4.add_trace(go.Bar(
    x=age_default.index.astype(str),
    y=age_default.values,
    marker_color='coral',
    hovertemplate='Age: %{x}<br>Default Rate: %{y:.1f}%<extra></extra>'
))
tab4.update_layout(
    title='Default Rate By Age Group',
    xaxis_title='Age Group',
    yaxis_title='Default Rate (%)',
    template='plotly_white',
    height=500)

# Tab 5: Default Rate By Late Payment History
late_default = df.groupby('Total Late Payments')['Defaulted'].mean() * 100
late_default = late_default[late_default.index <= 10]

tab5 = go.Figure()
tab5.add_trace(go.Scatter(
    x=late_default.index,
    y=late_default.values,
    mode='lines+markers',
    line=dict(color='red', width=2),
    marker=dict(size=8),
    hovertemplate='Late Payments: %{x}<br>Default Rate: %{y:.1f}%<extra></extra>'
))
tab5.update_layout(
    title='Default Rate By Number Of Late Payments',
    xaxis_title='Total Late Payments',
    yaxis_title='Default Rate (%)',
    template='plotly_white',
    height=500)

# Tab 6: Key Business Insights
tab6 = go.Figure()
insights = [
    ("Total Borrowers Analysed", "149,999"),
    ("Overall Default Rate",     "6.7%"),
    ("Model AUC Score",          f"{xgb_auc:.3f}"),
    ("Defaulters Caught",        f"{tp/y_test.sum()*100:.1f}%"),
    ("Top Risk Factor",          "Late Payment History"),
    ("Second Risk Factor",       "High Credit Utilization"),
]
for i, (label, value) in enumerate(insights):
    tab6.add_annotation(
        text=f"<b>{label}</b><br>{value}",
        xref="paper", yref="paper",
        x=0.25 if i % 2 == 0 else 0.75,
        y=0.85 - (i // 2) * 0.35,
        showarrow=False,
        font=dict(size=16, color="#2c3e50"),
        bgcolor="#f0f4f8",
        bordercolor="#2c3e50",
        borderwidth=1,
        borderpad=10
    )
tab6.update_layout(
    title='Key Business Insights',
    template='plotly_white',
    height=500,
    xaxis=dict(visible=False),
    yaxis=dict(visible=False)
)

# Build Tabbed HTML Dashboard
html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Loan Default Prediction</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f9f9f9;
        }}
        h1 {{
            text-align: center;
            color: #2c3e50;
            margin-bottom: 5px;
        }}
        p.subtitle {{
            text-align: center;
            color: #666;
            margin-bottom: 20px;
            font-size: 14px;
        }}
        .tab-container {{
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 20px;
        }}
        .tab-btn {{
            padding: 10px 18px;
            background-color: #e0e0e0;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 13px;
            font-weight: bold;
            transition: all 0.3s;
        }}
        .tab-btn:hover {{
            background-color: #2c3e50;
            color: white;
        }}
        .tab-btn.active {{
            background-color: #2c3e50;
            color: white;
        }}
        .tab-content {{
            display: none;
            background: white;
            border-radius: 12px;
            padding: 15px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .tab-content.active {{
            display: block;
        }}
        .footer {{
            text-align: center;
            margin-top: 20px;
            color: #999;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <h1>Loan Default Prediction</h1>
    <p class="subtitle">Machine Learning Analysis | 149,999 Borrowers | Logistic Regression · Random Forest · XGBoost</p>

    <div class="tab-container">
        <button class="tab-btn active" onclick="showTab('models', event)">Model Comparison</button>
        <button class="tab-btn" onclick="showTab('matrix', event)">Confusion Matrix</button>
        <button class="tab-btn" onclick="showTab('importance', event)">Feature Importance</button>
        <button class="tab-btn" onclick="showTab('age', event)">Default By Age</button>
        <button class="tab-btn" onclick="showTab('late', event)">Default By Late Payments</button>
        <button class="tab-btn" onclick="showTab('insights', event)">Key Insights</button>
    </div>

    <div id="models"     class="tab-content active">{tab1.to_html(full_html=False, include_plotlyjs='cdn')}</div>
    <div id="matrix"     class="tab-content">{tab2.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div id="importance" class="tab-content">{tab3.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div id="age"        class="tab-content">{tab4.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div id="late"       class="tab-content">{tab5.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div id="insights"   class="tab-content">{tab6.to_html(full_html=False, include_plotlyjs=False)}</div>

    <script>
        function showTab(tabId, event) {{
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            event.target.classList.add('active');
        }}
    </script>

    <p class="footer">Built with Python | scikit-learn · XGBoost · plotly | Data: Give Me Some Credit (Kaggle)</p>
</body>
</html>"""

with open("visuals/loan_default_dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("✅ visuals/loan_default_dashboard.html saved!")
print("\n✅ Phase 7 done — Dashboard Complete!")
print("\n✅ Project Complete!")