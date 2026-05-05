# 🔍 အခန်း (၃) - Defect Detection (Image-based)

## Image-based Defect Detection ဆိုတာ ဘာလဲ

**Defect Detection** သည် industrial product များ၏ image များမှ defect များကို computer vision ဖြင့် ရှာဖွေခြင်းဖြစ်သည်။

---

## Defect Detection Datasets

### Anomaly Detection (ပုံမှန်မဟုတ်သော အရာ ရှာဖွေခြင်း)

| Dataset | Domain | Images | Defect Types |
|---------|--------|--------|-------------|
| **MVTec AD** | Industrial inspection | 5,354 | 15 categories |
| **MVTec AD 2** | Domain shift | 5,726 | 10 categories |
| **MVTec LOCO AD** | Logical anomalies | 3,644 | 5 categories |
| **BTAD** | Surface defects | 2,830 | 3 products |
| **MPDD / MPDD2** | Metal parts | 3,000+ | 6 defect types |
| **HSS-IAD** | Subtle defects | 5,000+ | Multi-class |
| **Eyecandies** | Conveyor belt | 36,000+ | 10 categories |

### Defect Classification (ချို့ယွင်းမှု အမျိုးအစား ခွဲခြားခြင်း)

| Dataset | Domain | Images | Defect Types |
|---------|--------|--------|-------------|
| **NEU Surface Defect** | Steel strip | 1,800 | 6 types |
| **GC10-DET** | Metal surface | 3,570 | 10 types |
| **Casting Product Images** | Cast parts | 7,348 | 2 classes |
| **Magnetic Tile Defect** | Magnetic tiles | 1,344 | 5 types |
| **Large Scale Wood Defects** | Wood surface | 12,000+ | 7 types |
| **AITEX Fabric Image** | Textile fabrics | 245 | 7 types |

### Instance Segmentation

| Dataset | Domain | Task |
|---------|--------|------|
| **MVTec D2S** | Warehouse | Instance segmentation |
| **BSData** | Ball screw | Surface defect segmentation |
| **KolektorSDD** | Industrial parts | Defect segmentation |

---

## Image Preprocessing

```python
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def preprocess_image(image_path, target_size=(256, 256)):
    """Image preprocessing"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0  # Normalize
    return img

def create_data_generator():
    """Data augmentation generator"""
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        zoom_range=0.1,
        fill_mode='nearest'
    )
```

---

## CNN Models for Defect Detection

### 1. Simple CNN

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def build_simple_cnn(input_shape, n_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(n_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
```

### 2. Transfer Learning (ResNet, VGG)

```python
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense

def build_transfer_model(input_shape, n_classes):
    """Transfer learning model"""
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze base model layers
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    predictions = Dense(n_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
```

---

## Anomaly Detection for Images

### Autoencoder Approach

```python
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.models import Model

def build_autoencoder(input_shape):
    """Autoencoder for anomaly detection"""
    # Encoder
    input_img = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    encoded = MaxPooling2D((2, 2), padding='same')(x)

    # Decoder
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(encoded)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    decoded = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)

    model = Model(input_img, decoded)
    model.compile(optimizer='adam', loss='mse')
    return model

# Training (normal images only)
autoencoder = build_autoencoder((256, 256, 3))
autoencoder.fit(normal_images, normal_images, epochs=50, batch_size=32)

# Anomaly detection
reconstructed = autoencoder.predict(test_images)
reconstruction_error = np.mean(np.abs(test_images - reconstructed), axis=(1, 2, 3))
threshold = np.percentile(reconstruction_error, 95)
anomalies = reconstruction_error > threshold
```

---

## Practical Example: MVTec AD Anomaly Detection

```python
import os
import cv2
import numpy as np
from tensorflow.keras.applications import ResNet50
from sklearn.ensemble import IsolationForest

def load_mvtec_category(category_path):
    """MVTec AD category load ခြင်း"""
    train_good = os.path.join(category_path, 'train', 'good')
    test_good = os.path.join(category_path, 'test', 'good')
    test_defect = os.path.join(category_path, 'test', 'defective')

    images = {'train': [], 'test_good': [], 'test_defect': []}

    for img_file in os.listdir(train_good):
        img = cv2.imread(os.path.join(train_good, img_file))
        img = cv2.resize(img, (256, 256))
        images['train'].append(img)

    return images

def extract_features(images, model):
    """Feature extraction using pretrained model"""
    features = []
    for img in images:
        img = np.expand_dims(img, axis=0)
        img = img / 255.0
        feature = model.predict(img, verbose=0)
        features.append(feature.flatten())
    return np.array(features)

# Feature extraction
base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
train_features = extract_features(images['train'], base_model)

# Anomaly detection with Isolation Forest
clf = IsolationForest(contamination=0.1, random_state=42)
clf.fit(train_features)

# Test
test_features = extract_features(images['test_defect'], base_model)
predictions = clf.predict(test_features)
```

---

## Evaluation Metrics

| Metric | Formula | Use Case |
|--------|---------|----------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Balanced data |
| **Precision** | TP/(TP+FP) | False positive လျှော့ချ |
| **Recall** | TP/(TP+FN) | False negative လျှော့ချ |
| **F1-Score** | 2*P*R/(P+R) | Imbalanced data |
| **AUC-ROC** | Area under ROC curve | Threshold selection |
| **IoU** | Intersection over Union | Segmentation |

---

## လေ့ကျင့်ခန်း

1. MVTec AD dataset မှ category တစ်ခုကို load ပြီး preprocessing လုပ်ပါ
2. Transfer learning (ResNet) ဖြင့် defect classification model train လုပ်ပါ
3. Autoencoder ဖြင့် anomaly detection လုပ်ပြီး reconstruction error plot ပါ

---

**နောက်အခန်း:** [Time-Series Forecasting](./04-time-series.md)
