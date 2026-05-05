# 🔧 အခန်း (၅) - Condition Monitoring

## Condition Monitoring ဆိုတာ ဘာလဲ

**Condition Monitoring** သည် စက်ပစ္စည်းများ၏ လက်ရှိအခြေအနေကို sensor data ဖြင့် စောင့်ကြည့်ခြင်းဖြစ်သည်။

---

## Condition Monitoring Datasets

### Rotating Machinery

| Dataset | Component | Measurements | Run-to-Failure |
|---------|-----------|--------------|----------------|
| **CWRU Bearing** | Bearing | Vibration | Yes |
| **NASA Bearing** | Bearing | Vibration | Yes |
| **FEMTO (PRONOSTIA)** | Bearing | Vibration + Temp | Yes |
| **Paderborn University** | Bearing | Vibration + Current | Yes |
| **Milling / Milling Wear** | Tool | Acoustic + Vibration | Yes |
| **Gearbox Fault** | Gearbox | Vibration | No |
| **Degradation Robot Arm** | Robot | Position accuracy | Yes |

### Hydraulic Systems

| Dataset | Measurements | Fault Types |
|---------|--------------|-------------|
| **Condition Monitoring Hydraulic** | 17 sensors | 6 fault types |

### Process Systems

| Dataset | Measurements | Use Case |
|---------|--------------|----------|
| **Production Plant** | Process variables | Degradation prediction |
| **Control Loop** | Control signals | Oscillation detection |
| **DAMADICS** | Process variables | Actuator faults |

---

## Health Indicator Construction

### Statistical Health Indicators

```python
def compute_health_indicators(signal, baseline_signal):
    """Health indicators တွက်ခြင်း"""
    # Baseline statistics
    baseline_mean = np.mean(baseline_signal)
    baseline_std = np.std(baseline_signal)

    # Current statistics
    current_mean = np.mean(signal)
    current_std = np.std(signal)
    current_rms = np.sqrt(np.mean(signal**2))

    # Health indicators
    hi = {
        'mean_shift': abs(current_mean - baseline_mean) / baseline_std,
        'std_ratio': current_std / baseline_std,
        'rms_ratio': current_rms / np.sqrt(np.mean(baseline_signal**2)),
        'kurtosis': kurtosis(signal),
        'crest_factor': np.max(np.abs(signal)) / current_rms
    }
    return hi
```

### Trend Analysis

```python
def analyze_degradation_trend(health_indicators, timestamps):
    """Degradation trend ခွဲခြမ်းစိတ်ဖြာခြင်း"""
    from scipy.stats import linregress

    # Linear trend
    slope, intercept, r_value, p_value, std_err = linregress(
        range(len(health_indicators)), health_indicators
    )

    # Exponential fit
    try:
        from scipy.optimize import curve_fit
        def exp_func(x, a, b, c):
            return a * np.exp(b * x) + c

        popt, _ = curve_fit(exp_func, range(len(health_indicators)),
                           health_indicators, p0=[1, 0.01, 0])
        exp_fit = exp_func(range(len(health_indicators)), *popt)
    except:
        exp_fit = None

    return {
        'slope': slope,
        'r_squared': r_value**2,
        'p_value': p_value,
        'exp_fit': exp_fit
    }
```

---

## Health Index Calculation

```python
def calculate_health_index(features, weights=None):
    """综合 health index တွက်ခြင်း"""
    if weights is None:
        weights = {k: 1.0 for k in features.keys()}

    # Normalize features to [0, 1]
    normalized = {}
    for key, value in features.items():
        # Assume lower is better for most features
        normalized[key] = 1.0 / (1.0 + value)

    # Weighted sum
    total_weight = sum(weights.values())
    hi = sum(normalized[k] * weights[k] for k in features.keys()) / total_weight

    return hi
```

---

## Threshold-based Monitoring

```python
class ConditionMonitor:
    def __init__(self, warning_threshold=0.7, alarm_threshold=0.9):
        self.warning_threshold = warning_threshold
        self.alarm_threshold = alarm_threshold
        self.history = []

    def update(self, health_index):
        """Health index update နှင့် alert check"""
        self.history.append(health_index)

        status = 'Normal'
        if health_index >= self.alarm_threshold:
            status = 'ALARM'
        elif health_index >= self.warning_threshold:
            status = 'Warning'

        return {
            'health_index': health_index,
            'status': status,
            'trend': self._calculate_trend()
        }

    def _calculate_trend(self):
        """Recent trend တွက်ခြင်း"""
        if len(self.history) < 10:
            return 0
        recent = self.history[-10:]
        return np.polyfit(range(len(recent)), recent, 1)[0]
```

---

## Practical Example: Bearing Health Monitoring

```python
import pandas as pd
import numpy as np
from scipy.stats import kurtosis

def monitor_bearing_health(data_path, window_size=1024):
    """Bearing health monitoring system"""
    data = pd.read_csv(data_path)

    health_indices = []
    timestamps = []

    for i in range(0, len(data) - window_size, window_size):
        segment = data['vibration'].iloc[i:i+window_size]

        # Extract features
        features = {
            'rms': np.sqrt(np.mean(segment**2)),
            'kurtosis': kurtosis(segment),
            'peak': np.max(np.abs(segment)),
            'crest_factor': np.max(np.abs(segment)) / np.sqrt(np.mean(segment**2))
        }

        # Calculate health index
        hi = calculate_health_index(features)
        health_indices.append(hi)
        timestamps.append(data['timestamp'].iloc[i])

    # Plot health degradation
    plt.figure(figsize=(12, 6))
    plt.plot(timestamps, health_indices)
    plt.axhline(y=0.7, color='orange', linestyle='--', label='Warning')
    plt.axhline(y=0.9, color='red', linestyle='--', label='Alarm')
    plt.xlabel('Time')
    plt.ylabel('Health Index')
    plt.title('Bearing Health Degradation')
    plt.legend()
    plt.show()

    return health_indices, timestamps
```

---

## Dashboard Integration

```python
def create_monitoring_dashboard(health_data, sensor_data):
    """Monitoring dashboard ဖန်တီးခြင်း"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # Health Index
    axes[0].plot(health_data['timestamp'], health_data['health_index'])
    axes[0].set_title('Health Index Trend')
    axes[0].set_ylabel('Health Index')

    # Raw Sensor Data
    axes[1].plot(sensor_data['timestamp'], sensor_data['vibration'])
    axes[1].set_title('Vibration Signal')
    axes[1].set_ylabel('Amplitude')

    # Feature Trends
    for feature in ['rms', 'kurtosis']:
        axes[2].plot(health_data['timestamp'],
                    health_data[feature], label=feature)
    axes[2].set_title('Feature Trends')
    axes[2].legend()

    plt.tight_layout()
    plt.show()
```

---

## လေ့ကျင့်ခန်း

1. NASA Bearing data ဖြင့် health indicator တွက်ပါ
2. Degradation trend ကို linear regression ဖြင့် ခွဲခြမ်းပါ
3. Warning/Alarm threshold သတ်မှတ်ပြီး monitoring dashboard ဖန်တီးပါ

---

**နောက်အခန်း:** [Advanced Level - Anomaly Detection Architecture](../../03-advanced/01-anomaly-detection.md)
