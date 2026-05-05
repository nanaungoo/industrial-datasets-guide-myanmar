# 🔀 အခန်း (၂) - Multi-Modal Industrial Systems

## Multi-Modal Data ဆိုတာ ဘာလဲ

**Multi-Modal** သည် data source အမျိုးမျိုးမှ ဒေတာများကို ပေါင်းစည်းအသုံးပြုခြင်းဖြစ်သည်။

---

## Multi-Modal Industrial Datasets

| Dataset | Modalities | Use Case |
|---------|------------|----------|
| **Eyecandies** | RGB + Depth + Normals | Anomaly detection |
| **MVTec 3D-AD** | RGB + 3D Point Cloud | 3D anomaly detection |
| **MVTec ITODD** | 2D + 3D + CAD | 6D pose estimation |
| **Paderborn University** | Vibration + Motor current | Fault diagnosis |
| **FEMTO** | Vibration + Temperature | RUL prediction |
| **Condition Monitoring Hydraulic** | 17 sensor types | Fault diagnosis |

---

## Multi-Modal Fusion Strategies

### 1. Early Fusion (Feature-level)

```python
def early_fusion(image_features, sensor_features):
    """Feature-level fusion"""
    # Concatenate features
    combined = np.concatenate([image_features, sensor_features], axis=-1)
    return combined

# Example
image_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
sensor_features = extract_sensor_features(sensor_data)

image_feat = image_model.predict(images)
combined = early_fusion(image_feat, sensor_features)

# Combined model
model = Dense(128, activation='relu')(combined)
output = Dense(n_classes, activation='softmax')(model)
```

### 2. Late Fusion (Decision-level)

```python
def late_fusion(predictions_list, weights=None):
    """Decision-level fusion"""
    if weights is None:
        weights = [1.0 / len(predictions_list)] * len(predictions_list)

    weighted_sum = sum(w * p for w, p in zip(weights, predictions_list))
    return weighted_sum / sum(weights)

# Example
image_pred = image_model.predict(image_data)  # [0.8, 0.1, 0.1]
sensor_pred = sensor_model.predict(sensor_data)  # [0.2, 0.7, 0.1]

fused = late_fusion([image_pred, sensor_pred], weights=[0.6, 0.4])
```

### 3. Intermediate Fusion (Representation-level)

```python
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Concatenate, Attention
from tensorflow.keras.models import Model

def build_intermediate_fusion(image_shape, sensor_shape, n_classes):
    """Intermediate fusion model"""
    # Image branch
    image_input = Input(shape=image_shape, name='image_input')
    img_feat = tf.keras.applications.ResNet50(
        include_top=False, pooling='avg'
    )(image_input)
    img_feat = Dense(128, activation='relu')(img_feat)

    # Sensor branch
    sensor_input = Input(shape=sensor_shape, name='sensor_input')
    sensor_feat = Dense(128, activation='relu')(sensor_input)
    sensor_feat = Dense(64, activation='relu')(sensor_feat)

    # Fusion
    merged = Concatenate()([img_feat, sensor_feat])
    merged = Dense(128, activation='relu')(merged)
    merged = tf.keras.layers.Dropout(0.3)(merged)
    output = Dense(n_classes, activation='softmax')(merged)

    model = Model(inputs=[image_input, sensor_input], outputs=output)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
```

---

## Attention-based Fusion

```python
class CrossModalAttention(tf.keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.units = units
        self.W_q = Dense(units)
        self.W_k = Dense(units)
        self.W_v = Dense(units)

    def call(self, query, key, value):
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        attention_weights = tf.nn.softmax(
            tf.matmul(Q, K, transpose_b=True) / tf.sqrt(float(self.units))
        )
        output = tf.matmul(attention_weights, V)
        return output, attention_weights

def build_attention_fusion(image_shape, sensor_shape, n_classes):
    """Attention-based fusion model"""
    # Image branch
    image_input = Input(shape=image_shape)
    img_feat = Dense(128, activation='relu')(image_input)

    # Sensor branch
    sensor_input = Input(shape=sensor_shape)
    sensor_feat = Dense(128, activation='relu')(sensor_input)

    # Cross-modal attention
    attention = CrossModalAttention(units=64)
    img_attended, _ = attention(sensor_feat, img_feat, img_feat)
    sensor_attended, _ = attention(img_feat, sensor_feat, sensor_feat)

    # Fusion
    merged = Concatenate()([img_attended, sensor_attended])
    merged = Dense(128, activation='relu')(merged)
    output = Dense(n_classes, activation='softmax')(merged)

    model = Model(inputs=[image_input, sensor_input], outputs=output)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
    return model
```

---

## Practical Example: Multi-Modal Fault Detection

```python
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

def load_multimodal_data():
    """Multi-modal data load ခြင်း"""
    # Image data
    images = []
    image_dir = 'data/images/'
    for img_file in os.listdir(image_dir):
        img = cv2.imread(os.path.join(image_dir, img_file))
        img = cv2.resize(img, (224, 224))
        images.append(img / 255.0)

    # Sensor data
    sensor_data = pd.read_csv('data/sensors.csv')
    sensor_features = sensor_data[['temperature', 'vibration',
                                     'pressure', 'current']].values

    # Labels
    labels = sensor_data['fault_type'].values

    return np.array(images), sensor_features, labels

# Load data
images, sensors, labels = load_multimodal_data()

# Split
(img_train, img_test,
 sens_train, sens_test,
 y_train, y_test) = train_test_split(images, sensors, labels, test_size=0.2)

# Build model
model = build_intermediate_fusion(
    image_shape=(224, 224, 3),
    sensor_shape=(4,),
    n_classes=4
)

# Train
model.fit(
    [img_train, sens_train], y_train,
    validation_data=([img_test, sens_test], y_test),
    epochs=50, batch_size=32
)
```

---

## Domain Adaptation

Industrial data တွင် domain shift ဖြစ်တတ်သည်။

### Datasets with Domain Shift

| Dataset | Domains |
|---------|---------|
| **MVTec AD 2** | Different lighting |
| **AeBAD** | Different inspection conditions |
| **MIMII DG** | Different operating conditions |

### Domain Adaptation Techniques

```python
def domain_adaptation_loss(source_features, target_features):
    """MMD (Maximum Mean Discrepancy) loss"""
    # Gaussian kernel
    def gaussian_kernel(x, y, sigma=1.0):
        diff = x[:, None] - y[None, :]
        return np.exp(-np.sum(diff**2, axis=-1) / (2 * sigma**2))

    K_ss = gaussian_kernel(source_features, source_features)
    K_tt = gaussian_kernel(target_features, target_features)
    K_st = gaussian_kernel(source_features, target_features)

    mmd = np.mean(K_ss) + np.mean(K_tt) - 2 * np.mean(K_st)
    return mmd
```

---

## လေ့ကျင့်ခန်း

1. Eyecandies dataset ဖြင့် RGB + Depth fusion model တည်ဆောက်ပါ
2. Early, Late, Intermediate fusion ၃ မျိုးကို နှိုင်းယှဉ်ပါ
3. Cross-modal attention mechanism implement လုပ်ပါ

---

**နောက်အခန်း:** [Large-Scale Data Pipeline Design](./03-data-pipeline.md)
