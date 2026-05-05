# 📥 အခန်း (၃) - Data Loading နှင့် Basic Analysis

## Environment Setup

Industrial data analysis အတွက် Python library များ လိုအပ်သည်။

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Data Loading Patterns

### CSV Data Loading

```python
import pandas as pd
import numpy as np

# Load time-series data
df = pd.read_csv('sensor_data.csv', parse_dates=['timestamp'])
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
```

### Image Data Loading

```python
import os
from PIL import Image
import matplotlib.pyplot as plt

def load_images_from_folder(folder, label):
    images = []
    labels = []
    for filename in os.listdir(folder):
        img = Image.open(os.path.join(folder, filename))
        if img is not None:
            images.append(np.array(img))
            labels.append(label)
    return images, labels

# Load defect and normal images
defect_imgs, defect_labels = load_images_from_folder('defect/', 1)
normal_imgs, normal_labels = load_images_from_folder('normal/', 0)
```

### Multi-sensor Data Loading

```python
def load_multi_sensor(base_path, sensors):
    """Multiple sensor data ကို load ခြင်း"""
    dfs = {}
    for sensor in sensors:
        path = f"{base_path}/{sensor}.csv"
        dfs[sensor] = pd.read_csv(path, parse_dates=['timestamp'])
    return dfs

sensors = ['temperature', 'vibration', 'pressure']
data = load_multi_sensor('data/', sensors)
```

---

## Basic Data Analysis (EDA)

### 1. Data Overview

```python
def data_overview(df):
    """Dataset ၏ အခြေခံ အချက်အလက်များ"""
    print("=" * 50)
    print("DATA OVERVIEW")
    print("=" * 50)
    print(f"Shape: {df.shape}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")
```

### 2. Time-Series Visualization

```python
import matplotlib.pyplot as plt

def plot_time_series(df, columns, title="Time Series Data"):
    """Time-series data ကို plot ခြင်း"""
    fig, axes = plt.subplots(len(columns), 1, figsize=(12, 4*len(columns)))
    for i, col in enumerate(columns):
        axes[i].plot(df['timestamp'], df[col])
        axes[i].set_title(f'{col} over Time')
        axes[i].set_xlabel('Time')
        axes[i].set_ylabel(col)
    plt.tight_layout()
    plt.savefig('time_series_plot.png', dpi=150)
    plt.show()

# Usage
plot_time_series(df, ['temperature', 'vibration', 'pressure'])
```

### 3. Distribution Analysis

```python
def plot_distributions(df, columns):
    """Feature distribution များကို plot ခြင်း"""
    fig, axes = plt.subplots(2, len(columns), figsize=(5*len(columns), 8))
    for i, col in enumerate(columns):
        # Histogram
        axes[0, i].hist(df[col], bins=50, edgecolor='black')
        axes[0, i].set_title(f'{col} Distribution')

        # Box plot
        axes[1, i].boxplot(df[col].dropna())
        axes[1, i].set_title(f'{col} Box Plot')
    plt.tight_layout()
    plt.show()
```

### 4. Correlation Analysis

```python
def plot_correlation(df, columns):
    """Feature correlation ကို plot ခြင်း"""
    corr = df[columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.show()
```

---

## Practical Example: CWRU Bearing Data

```python
# CWRU Bearing Dataset Analysis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
normal = pd.read_csv('normal_0.csv')
fault_inner = pd.read_csv('inner_race_007.csv')
fault_outer = pd.read_csv('outer_race_007.csv')

# Plot comparison
fig, axes = plt.subplots(3, 1, figsize=(12, 8))
axes[0].plot(normal['acceleration'][:1000])
axes[0].set_title('Normal Bearing')
axes[1].plot(fault_inner['acceleration'][:1000])
axes[1].set_title('Inner Race Fault')
axes[2].plot(fault_outer['acceleration'][:1000])
axes[2].set_title('Outer Race Fault')
plt.tight_layout()
plt.show()

# Statistical features
def extract_features(signal):
    return {
        'mean': np.mean(signal),
        'std': np.std(signal),
        'rms': np.sqrt(np.mean(signal**2)),
        'peak': np.max(np.abs(signal)),
        'kurtosis': pd.Series(signal).kurtosis(),
        'skewness': pd.Series(signal).skew()
    }

features_normal = extract_features(normal['acceleration'])
features_fault = extract_features(fault_inner['acceleration'])
print("Normal:", features_normal)
print("Fault:", features_fault)
```

---

## Data Quality Checks

### Missing Values

```python
def check_missing(df):
    """Missing value စစ်ဆေးခြင်း"""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    result = pd.DataFrame({
        'Missing': missing,
        'Percentage': missing_pct
    })
    return result[result['Missing'] > 0]
```

### Outlier Detection

```python
def detect_outliers_iqr(df, column):
    """IQR method ဖြင့် outlier ရှာဖွေခြင်း"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower) | (df[column] > upper)]
    return outliers, lower, upper
```

### Data Type Validation

```python
def validate_data_types(df, expected_types):
    """Data type စစ်ဆေးခြင်း"""
    issues = []
    for col, expected in expected_types.items():
        if col in df.columns:
            actual = str(df[col].dtype)
            if actual != expected:
                issues.append(f"{col}: expected {expected}, got {actual}")
    return issues
```

---

## လေ့ကျင့်ခန်း

1. CWRU Bearing Dataset ကို load ပြီး basic statistics ထုတ်ပါ
2. Time-series data ကို matplotlib ဖြင့် plot ပါ
3. Missing values နှင့် outliers ကို စစ်ဆေးပါ

---

**နောက်အခန်း:** [Data Preprocessing နှင့် Feature Engineering](./04-preprocessing.md)
