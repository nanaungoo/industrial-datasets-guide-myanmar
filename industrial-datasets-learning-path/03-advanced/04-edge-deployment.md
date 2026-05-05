# ⚡ အခန်း (၄) - Edge Deployment နှင့် Production Systems

## Edge Deployment ဆိုတာ ဘာလဲ

**Edge Deployment** သည် ML model ကို cloud မဟုတ်ဘဲ factory floor, machine စသည့် edge device တွင် deploy ခြင်းဖြစ်သည်။

---

## Edge vs Cloud Deployment

| Aspect | Edge | Cloud |
|--------|------|-------|
| Latency | Low (< 100ms) | High (100ms+) |
| Connectivity | Offline capable | Internet required |
| Compute | Limited | Unlimited |
| Cost | Hardware | Pay-per-use |
| Use Case | Real-time control | Batch processing |

---

## Model Optimization for Edge

### 1. Model Quantization

```python
import tensorflow as tf

def quantize_model(model_path, output_path):
    """Model quantization"""
    converter = tf.lite.TFLiteConverter.from_saved_model(model_path)

    # Dynamic range quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Full integer quantization
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()

    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    print(f"Original size: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    print(f"Quantized size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
```

### 2. Model Pruning

```python
import tensorflow_model_optimization as tfmot

def prune_model(model, X_train, y_train):
    """Model pruning"""
    prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude

    pruning_params = {
        'pruning_schedule': tfmot.sparsity.keras.ConstantSparsity(
            target_sparsity=0.5,
            begin_step=0,
            end_step=1000
        )
    }

    pruned_model = prune_low_magnitude(model, **pruning_params)
    pruned_model.compile(optimizer='adam', loss='mse')

    pruned_model.fit(X_train, y_train, epochs=10)

    # Strip pruning wrappers
    final_model = tfmot.sparsity.keras.strip_pruning(pruned_model)
    return final_model
```

### 3. Knowledge Distillation

```python
def distill_model(teacher_model, student_model, X_train, temperature=3.0):
    """Knowledge distillation"""
    teacher_preds = teacher_model.predict(X_train)

    student_model.compile(optimizer='adam', loss='mse')
    student_model.fit(X_train, teacher_preds, epochs=50)

    return student_model
```

---

## TFLite Inference

```python
import tflite_runtime.interpreter as tflite

class EdgeInference:
    def __init__(self, model_path):
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, input_data):
        """Single prediction"""
        self.interpreter.set_tensor(
            self.input_details[0]['index'], input_data
        )
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(
            self.output_details[0]['index']
        )
        return output

    def predict_batch(self, input_batch):
        """Batch prediction"""
        predictions = []
        for data in input_batch:
            pred = self.predict(np.expand_dims(data, axis=0))
            predictions.append(pred[0])
        return np.array(predictions)
```

---

## ONNX Runtime Deployment

```python
import onnxruntime as ort

class ONNXInference:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, input_data):
        """ONNX prediction"""
        result = self.session.run(None, {self.input_name: input_data})
        return result[0]
```

---

## Raspberry Pi Deployment

```python
# Raspberry Pi တွင် TFLite model run ခြင်း
import numpy as np
import tflite_runtime.interpreter as tflite
import RPi.GPIO as GPIO
import time

class RaspberryPiPredictor:
    def __init__(self, model_path, sensor_pins):
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.sensor_pins = sensor_pins

        GPIO.setmode(GPIO.BCM)
        for pin in sensor_pins.values():
            GPIO.setup(pin, GPIO.IN)

    def read_sensors(self):
        """Sensor data ဖတ်ခြင်း"""
        data = {}
        for name, pin in self.sensor_pins.items():
            data[name] = GPIO.input(pin)
        return data

    def run_inference(self):
        """Real-time inference"""
        sensor_data = self.read_sensors()
        input_data = np.array([list(sensor_data.values())], dtype=np.float32)

        self.interpreter.set_tensor(
            self.interpreter.get_input_details()[0]['index'], input_data
        )
        self.interpreter.invoke()

        prediction = self.interpreter.get_tensor(
            self.interpreter.get_output_details()[0]['index']
        )
        return prediction[0]
```

---

## Production System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  Production System                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │  Edge    │    │  Edge    │    │  Edge    │              │
│  │ Device 1 │    │ Device 2 │    │ Device 3 │              │
│  └────┬─────┘    └────┬─────┘    └────┬─────┘              │
│       │               │               │                     │
│       └───────────────┼───────────────┘                     │
│                       │                                     │
│                ┌──────┴──────┐                              │
│                │   Gateway   │                              │
│                └──────┬──────┘                              │
│                       │                                     │
│       ┌───────────────┼───────────────┐                     │
│       │               │               │                     │
│  ┌────┴─────┐   ┌────┴─────┐   ┌────┴─────┐              │
│  │  Model   │   │  Data    │   │  Alert   │              │
│  │  Server  │   │  Lake    │   │  System  │              │
│  └──────────┘   └──────────┘   └──────────┘              │
│                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │Dashboard │    │  Mobile  │    │   API    │              │
│  │   Web    │    │   App    │    │ Gateway  │              │
│  └──────────┘    └──────────┘    └──────────┘              │
└─────────────────────────────────────────────────────────────┘
```

---

## Monitoring & Logging

```python
import logging
from datetime import datetime

class ProductionMonitor:
    def __init__(self, log_path):
        logging.basicConfig(
            filename=log_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        self.metrics = {
            'inference_count': 0,
            'error_count': 0,
            'avg_latency': 0,
            'predictions': []
        }

    def log_prediction(self, input_data, prediction, latency):
        """Prediction log ခြင်း"""
        self.metrics['inference_count'] += 1
        self.metrics['predictions'].append({
            'timestamp': datetime.now().isoformat(),
            'input': input_data.tolist(),
            'prediction': prediction.tolist(),
            'latency': latency
        })

        # Update average latency
        n = self.metrics['inference_count']
        self.metrics['avg_latency'] = (
            (self.metrics['avg_latency'] * (n-1) + latency) / n
        )

        self.logger.info(f"Prediction: {prediction}, Latency: {latency:.3f}s")

    def log_error(self, error):
        """Error log ခြင်း"""
        self.metrics['error_count'] += 1
        self.logger.error(f"Error: {str(error)}")
```

---

## A/B Testing

```python
class ABTestManager:
    def __init__(self, model_a, model_b, traffic_split=0.5):
        self.model_a = model_a
        self.model_b = model_b
        self.traffic_split = traffic_split
        self.results = {'a': [], 'b': []}

    def predict(self, input_data, user_id):
        """A/B test prediction"""
        # Deterministic assignment based on user_id
        if hash(user_id) % 100 < self.traffic_split * 100:
            prediction = self.model_a.predict(input_data)
            self.results['a'].append(prediction)
            return prediction, 'a'
        else:
            prediction = self.model_b.predict(input_data)
            self.results['b'].append(prediction)
            return prediction, 'b'

    def get_results(self):
        """A/B test results"""
        return {
            'model_a': {
                'count': len(self.results['a']),
                'avg_prediction': np.mean(self.results['a'])
            },
            'model_b': {
                'count': len(self.results['b']),
                'avg_prediction': np.mean(self.results['b'])
            }
        }
```

---

## လေ့ကျင့်ခန်း

1. TensorFlow Lite ဖြင့် model quantization လုပ်ပါ
2. ONNX Runtime ဖြင့် inference speed benchmark လုပ်ပါ
3. Raspberry Pi အတွက် edge inference script ရေးပါ

---

**နောက်အခန်း:** [Additional Resources](../resources.md)
