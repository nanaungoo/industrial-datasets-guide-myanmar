# ⚠️ အခန်း (၂) - Fault Detection နှင့် Diagnosis

## Fault Detection vs Diagnosis

| Concept | ရှင်းလင်းချက် |
|---------|--------------|
| **Fault Detection** | ချို့ယွင်းမှု ရှိ/မရှိ သိရှိခြင်း |
| **Fault Diagnosis** | ချို့ယွင်းမှု အမျိုးအစား ခွဲခြားခြင်း |
| **Fault Isolation** | ချို့ယွင်းမှု တည်နေရာ ရှာဖွေခြင်း |

---

## Fault Detection Datasets

### Bearing Fault Datasets

| Dataset | Features | Fault Types |
|---------|----------|-------------|
| **CWRU Bearing** | Vibration (accelerometer) | Inner race, Outer race, Ball |
| **Paderborn University** | Vibration + Motor current | Inner race, Outer race, Combined |
| **NASA Bearing** | Vibration (4 bearings) | Run-to-failure |
| **FEMTO (PRONOSTIA)** | Vibration + Temperature | Run-to-failure |

### Process Fault Datasets

| Dataset | Features | Fault Types |
|---------|----------|-------------|
| **Tennessee Eastman** | 52 variables | 21 fault types |
| **DAMADICS** | Process variables | Actuator faults |
| **IndPenSim** | 33 variables | Process faults |
| **Control Loop** | Control signals | Oscillation |

### Vehicle/Machine Fault Datasets

| Dataset | Features | Fault Types |
|---------|----------|-------------|
| **APS Failure (Scania)** | 170 features | APS component failure |
| **Diesel Engine** | Pressure curves | Engine faults |
| **Gearbox Fault** | Vibration | Gear/bearing faults |
| **CNC Mill Tool Wear** | Acoustic emission | Tool wear levels |

---

## Feature Extraction for Fault Detection

### Time-Domain Features

```python
def time_domain_features(signal):
    """Time-domain features ထုတ်ခြင်း"""
    return {
        'mean': np.mean(signal),
        'std': np.std(signal),
        'rms': np.sqrt(np.mean(signal**2)),
        'peak': np.max(np.abs(signal)),
        'peak_to_peak': np.max(signal) - np.min(signal),
        'crest_factor': np.max(np.abs(signal)) / np.sqrt(np.mean(signal**2)),
        'kurtosis': kurtosis(signal),
        'skewness': skew(signal),
        'shape_factor': np.sqrt(np.mean(signal**2)) / np.mean(np.abs(signal)),
        'impulse_factor': np.max(np.abs(signal)) / np.mean(np.abs(signal))
    }
```

### Frequency-Domain Features

```python
def frequency_domain_features(signal, fs=12000):
    """Frequency-domain features ထုတ်ခြင်း"""
    fft_vals = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), 1/fs)

    # Power spectral density
    psd = fft_vals**2 / len(signal)

    return {
        'spectral_mean': np.mean(fft_vals),
        'spectral_std': np.std(fft_vals),
        'spectral_max': np.max(fft_vals),
        'dominant_freq': freqs[np.argmax(fft_vals)],
        'spectral_energy': np.sum(psd),
        'spectral_entropy': -np.sum(psd * np.log2(psd + 1e-12)),
        'freq_center': np.sum(freqs * psd) / np.sum(psd)
    }
```

### Time-Frequency Features (Wavelet)

```python
import pywt

def wavelet_features(signal, wavelet='db4', level=5):
    """Wavelet-based features ထုတ်ခြင်း"""
    coeffs = pywt.wavedec(signal, wavelet, level=level)

    features = {}
    for i, coeff in enumerate(coeffs):
        features[f'wavelet_energy_{i}'] = np.sum(coeff**2)
        features[f'wavelet_std_{i}'] = np.std(coeff)
        features[f'wavelet_entropy_{i}'] = -np.sum(
            (coeff**2) * np.log2(coeff**2 + 1e-12)
        )

    return features
```

---

## Fault Detection Models

### 1. Traditional ML Approach

```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

def train_fault_detector(X_train, y_train, X_test, y_test):
    """Fault detection model train ခြင်း"""
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100),
        'SVM': SVC(kernel='rbf', probability=True)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        print(f"\n{'='*50}")
        print(f"Model: {name}")
        print(classification_report(y_test, y_pred))
        results[name] = model

    return results
```

### 2. Deep Learning Approach (1D CNN)

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

def build_cnn_fault_detector(input_shape, n_classes):
    """1D CNN fault detection model"""
    model = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=input_shape),
        MaxPooling1D(2),
        Conv1D(128, 3, activation='relu'),
        MaxPooling1D(2),
        Conv1D(256, 3, activation='relu'),
        MaxPooling1D(2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(n_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
```

### 3. Ensemble Approach

```python
from sklearn.ensemble import VotingClassifier

def create_ensemble():
    """Ensemble model ဖန်တီးခြင်း"""
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=100)),
        ('gb', GradientBoostingClassifier(n_estimators=100)),
        ('svm', SVC(kernel='rbf', probability=True))
    ]
    return VotingClassifier(estimators=estimators, voting='soft')
```

---

## Practical Example: CWRU Bearing Fault Diagnosis

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Features ထုတ်ခြင်း
def extract_bearing_features(data, window_size=1024):
    features_list = []
    labels = []

    for label, signals in data.items():
        for i in range(0, len(signals) - window_size, window_size // 2):
            segment = signals[i:i+window_size]
            features = time_domain_features(segment)
            features.update(frequency_domain_features(segment))
            features_list.append(features)
            labels.append(label)

    return pd.DataFrame(features_list), labels

# Data preparation
data = {
    'normal': normal_signal,
    'inner_race': inner_race_signal,
    'outer_race': outer_race_signal,
    'ball': ball_fault_signal
}

X, y = extract_bearing_features(data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Model training
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
```

---

## လေ့ကျင့်ခန်း

1. CWRU Bearing data ဖြင့် fault type classification model train လုပ်ပါ
2. Time-domain နှင့် frequency-domain features ထုတ်ပြီး comparison လုပ်ပါ
3. Ensemble model ဖြင့် performance တိုးတက်မှု စစ်ဆေးပါ

---

**နောက်အခန်း:** [Defect Detection (Image-based)](./03-defect-detection.md)
