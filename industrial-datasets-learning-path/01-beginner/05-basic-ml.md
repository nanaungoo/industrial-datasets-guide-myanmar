# 🤖 အခန်း (၅) - Basic ML Models မိတ်ဆက်

## Industrial Data အတွက် ML

Industrial data တွင် အဓိက ML task ၃ ခု ရှိသည်။

---

## 1. Classification (ခွဲခြားခြင်း)

Normal vs Fault ကဲ့သို့ class များ ခွဲခြားခြင်း

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Features နှင့် target ခွဲခြားခြင်း
X = df[feature_columns]
y = df['label']  # 0=Normal, 1=Fault

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
```

### Classification Metrics

| Metric | ရှင်းလင်းချက် |
|--------|--------------|
| **Accuracy** | မှန်ကန်မှု ရာခိုင်နှုန်း |
| **Precision** | Positive prediction မှန်ကန်မှု |
| **Recall** | Actual positive ရှာဖွေနိုင်မှု |
| **F1-Score** | Precision နှင့် Recall ၏ harmonic mean |

---

## 2. Regression (ပြန်လည်ခန့်မှန်းခြင်း)

Continuous value ခန့်မှန်းခြင်း (ဥပမာ - RUL, temperature)

```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Model training
reg_model = GradientBoostingRegressor(n_estimators=100)
reg_model.fit(X_train, y_train)

# Prediction
y_pred = reg_model.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")
```

---

## 3. Clustering (အုပ်စုခွဲခြင်း)

Label မရှိသော data ကို အုပ်စုခွဲခြင်း

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Data scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

# Cluster analysis
for cluster in df['cluster'].unique():
    print(f"\nCluster {cluster}:")
    print(df[df['cluster'] == cluster][feature_columns].mean())
```

---

## Model Selection Guide

| Task | Data Type | အကြံပြု Model |
|------|-----------|---------------|
| Binary fault detection | Tabular | Random Forest, XGBoost |
| Multi-class diagnosis | Tabular | Random Forest, SVM |
| RUL prediction | Time-Series | LSTM, Gradient Boosting |
| Defect detection | Image | CNN, ResNet |
| Anomaly detection | Mixed | Isolation Forest, Autoencoder |

---

## Feature Importance

```python
def plot_feature_importance(model, feature_names, top_n=20):
    """Feature importance ကို plot ခြင်း"""
    importance = model.feature_importances_
    indices = np.argsort(importance)[-top_n:]

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importance[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Top Feature Importance')
    plt.tight_layout()
    plt.show()
```

---

## Practical Example: Bearing Fault Classification

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from scipy.stats import kurtosis, skew

# Load CWRU Bearing Data
def load_cwru_data():
    # Assume data is preprocessed
    normal = pd.read_csv('normal_features.csv')
    inner = pd.read_csv('inner_race_features.csv')
    outer = pd.read_csv('outer_race_features.csv')

    normal['label'] = 0
    inner['label'] = 1
    outer['label'] = 2

    return pd.concat([normal, inner, outer])

df = load_cwru_data()

# Features နှင့် Labels
feature_cols = ['mean', 'std', 'rms', 'peak', 'kurtosis', 'skewness']
X = df[feature_cols]
y = df['label']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred,
    target_names=['Normal', 'Inner Race', 'Outer Race']))

# Feature importance
plot_feature_importance(model, feature_cols)
```

---

## လေ့ကျင့်ခန်း

1. CWRU Bearing data ဖြင့် fault classification model ကို train လုပ်ပါ
2. Feature importance ကို plot ပြီး အရေးကြီးဆုံး feature များကို ရှာပါ
3. Model performance ကို confusion matrix ဖြင့် evaluate လုပ်ပါ

---

**နောက်အခန်း:** [Intermediate Level - Predictive Maintenance](../../02-intermediate/01-predictive-maintenance.md)
