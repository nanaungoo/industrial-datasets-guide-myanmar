# 🚨 အခန်း (၁) - Anomaly Detection Architecture

## Industrial Anomaly Detection ဆိုတာ ဘာလဲ

**Anomaly Detection** သည် industrial process တွင် ပုံမှန်မဟုတ်သော behavior များကို ရှာဖွေခြင်းဖြစ်သည်။

---

## Anomaly Types in Industrial Data

| Type | ရှင်းလင်းချက် | ဥပမာ |
|------|--------------|------|
| **Point Anomaly** | ဒေတာ point တစ်ခုတည်း ပုံမှန်မဟုတ်ခြင်း | Sudden spike |
| **Contextual Anomaly** | context အရ ပုံမှန်မဟုတ်ခြင်း | Night-time spike |
| **Collective Anomaly** | ဒေတာအုပ်စု ပုံမှန်မဟုတ်ခြင်း | Pattern change |

---

## Anomaly Detection Datasets

### Image-based Anomaly Detection

| Dataset | Domain | Approach | Features |
|---------|--------|----------|----------|
| **MVTec AD** | Industrial | Unsupervised | 15 categories, pixel-precise |
| **MVTec AD 2** | Domain shift | Unsupervised | Lighting variations |
| **MVTec LOCO AD** | Logical | Unsupervised | Logical + structural |
| **BTAD** | Surface | Unsupervised | Segmentation masks |
| **MPDD / MPDD2** | Metal parts | Unsupervised | Segmentation masks |
| **HSS-IAD** | Subtle defects | Unsupervised | Multi-class benchmark |
| **Eyecandies** | Conveyor | Multimodal | RGB + Depth + Normals |

### Time-Series Anomaly Detection

| Dataset | Domain | Features |
|---------|--------|----------|
| **BATADAL** | Water SCADA | Cyber attack detection |
| **Tennessee Eastman** | Chemical process | 21 fault types |
| **High Storage System** | Conveyor belt | Energy optimization |
| **Control Loop** | Process control | Oscillation detection |

---

## Anomaly Detection Approaches

### 1. Reconstruction-based (Autoencoder)

```python
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.models import Model

class AnomalyAutoencoder:
    def __init__(self, input_dim, encoding_dim=32):
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.model = self._build_model()
        self.threshold = None

    def _build_model(self):
        # Encoder
        input_layer = Input(shape=(self.input_dim,))
        encoded = Dense(128, activation='relu')(input_layer)
        encoded = Dropout(0.2)(encoded)
        encoded = Dense(64, activation='relu')(encoded)
        encoded = Dense(self.encoding_dim, activation='relu')(encoded)

        # Decoder
        decoded = Dense(64, activation='relu')(encoded)
        decoded = Dense(128, activation='relu')(decoded)
        decoded = Dense(self.input_dim, activation='sigmoid')(decoded)

        model = Model(input_layer, decoded)
        model.compile(optimizer='adam', loss='mse')
        return model

    def fit(self, X_train, epochs=50, batch_size=32):
        self.model.fit(X_train, X_train,
                      epochs=epochs,
                      batch_size=batch_size,
                      validation_split=0.1,
                      verbose=0)

        # Calculate threshold
        reconstructions = self.model.predict(X_train)
        mse = np.mean(np.power(X_train - reconstructions, 2), axis=1)
        self.threshold = np.percentile(mse, 95)

    def predict(self, X):
        reconstructions = self.model.predict(X)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        return mse > self.threshold, mse
```

### 2. One-Class SVM

```python
from sklearn.svm import OneClassSVM

def train_ocsvm(X_train, nu=0.1):
    """One-Class SVM train ခြင်း"""
    model = OneClassSVM(kernel='rbf', gamma='auto', nu=nu)
    model.fit(X_train)
    return model
```

### 3. Isolation Forest

```python
from sklearn.ensemble import IsolationForest

def train_isolation_forest(X_train, contamination=0.1):
    """Isolation Forest train ခြင်း"""
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42
    )
    model.fit(X_train)
    return model
```

### 4. Variational Autoencoder (VAE)

```python
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

class AnomalyVAE:
    def __init__(self, input_dim, latent_dim=16):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.model, self.encoder, self.decoder = self._build_model()

    def _build_model(self):
        # Encoder
        inputs = Input(shape=(self.input_dim,))
        h = Dense(128, activation='relu')(inputs)
        h = Dense(64, activation='relu')(h)

        z_mean = Dense(self.latent_dim)(h)
        z_log_var = Dense(self.latent_dim)(h)

        # Sampling
        def sampling(args):
            z_mean, z_log_var = args
            epsilon = K.random_normal(shape=(K.shape(z_mean)[0], self.latent_dim))
            return z_mean + K.exp(0.5 * z_log_var) * epsilon

        z = Lambda(sampling)([z_mean, z_log_var])

        # Decoder
        decoder_h = Dense(64, activation='relu')
        decoder_h2 = Dense(128, activation='relu')
        decoder_output = Dense(self.input_dim, activation='sigmoid')

        h_decoded = decoder_h(z)
        h_decoded = decoder_h2(h_decoded)
        outputs = decoder_output(h_decoded)

        # VAE model
        vae = Model(inputs, outputs)

        # Loss
        reconstruction_loss = tf.keras.losses.mse(inputs, outputs)
        kl_loss = -0.5 * K.sum(1 + z_log_var - K.square(z_mean) - K.exp(z_log_var), axis=-1)
        vae_loss = K.mean(reconstruction_loss + kl_loss)

        vae.add_loss(vae_loss)
        vae.compile(optimizer='adam')

        encoder = Model(inputs, z_mean)
        return vae, encoder, None
```

---

## Image Anomaly Detection

### PaDiM (Patch Distribution Modeling)

```python
import torch
import torch.nn as nn
from torchvision.models import wide_resnet50_2

class PaDiM:
    def __init__(self):
        self.backbone = wide_resnet50_2(pretrained=True)
        self.backbone.eval()

        # Remove classification head
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])

        self.mean = None
        self.cov = None

    def fit(self, train_loader):
        """Learn normal distribution"""
        features_list = []

        with torch.no_grad():
            for images in train_loader:
                features = self.features(images)
                features_list.append(features)

        # Calculate statistics
        features = torch.cat(features_list)
        self.mean = features.mean(dim=0)
        self.cov = torch.cov(features.T)

    def predict(self, test_images):
        """Calculate anomaly scores"""
        with torch.no_grad():
            features = self.features(test_images)

        # Mahalanobis distance
        diff = features - self.mean
        inv_cov = torch.inverse(self.cov)
        scores = torch.sqrt(torch.sum(diff @ inv_cov * diff, dim=-1))

        return scores
```

---

## Ensemble Anomaly Detection

```python
class EnsembleAnomalyDetector:
    def __init__(self):
        self.detectors = {
            'autoencoder': AnomalyAutoencoder(input_dim=100),
            'ocsvm': OneClassSVM(kernel='rbf', nu=0.1),
            'isolation_forest': IsolationForest(contamination=0.1)
        }
        self.weights = {'autoencoder': 0.4, 'ocsvm': 0.3, 'isolation_forest': 0.3}

    def fit(self, X_train):
        for name, detector in self.detectors.items():
            if name == 'autoencoder':
                detector.fit(X_train)
            else:
                detector.fit(X_train)

    def predict(self, X):
        scores = {}
        for name, detector in self.detectors.items():
            if name == 'autoencoder':
                _, score = detector.predict(X)
                scores[name] = score
            elif name == 'ocsvm':
                scores[name] = -detector.decision_function(X)
            else:
                scores[name] = -detector.decision_function(X)

        # Weighted ensemble
        ensemble_score = sum(
            self.weights[name] * scores[name] for name in scores
        )

        return ensemble_score
```

---

## Practical Example: MVTec AD Anomaly Detection

```python
import os
import cv2
import numpy as np
import torch
from torchvision import transforms

def load_mvtec_data(category, data_dir):
    """MVTec AD data load ခြင်း"""
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    train_dir = os.path.join(data_dir, category, 'train', 'good')
    test_dir = os.path.join(data_dir, category, 'test')

    train_images = []
    for img_file in os.listdir(train_dir):
        img = cv2.imread(os.path.join(train_dir, img_file))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        train_images.append(transform(img))

    return torch.stack(train_images)

# Training
detector = PaDiM()
train_loader = torch.utils.data.DataLoader(train_images, batch_size=32)
detector.fit(train_loader)

# Testing
test_scores = detector.predict(test_images)
```

---

## လေ့ကျင့်ခန်း

1. MVTec AD dataset မှ category တစ်ခုဖြင့် autoencoder anomaly detection လုပ်ပါ
2. Isolation Forest နှင့် One-Class SVM ကို နှိုင်းယှဉ်ပါ
3. Ensemble anomaly detector တည်ဆောက်ပြီး performance evaluate လုပ်ပါ

---

**နောက်အခန်း:** [Multi-Modal Industrial Systems](./02-multi-modal.md)
