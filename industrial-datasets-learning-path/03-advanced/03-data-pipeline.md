# 🏗️ အခန်း (၃) - Large-Scale Data Pipeline Design

## Industrial Data Pipeline ဆိုတာ ဘာလဲ

**Data Pipeline** သည် industrial data ကို collection, processing, storage, analysis အဆင့်များဖြင့် စီမံခြင်းဖြစ်သည်။

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Industrial Data Pipeline                  │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │  Data    │    │  Data    │    │  Data    │              │
│  │Collection│───▶│Processing│───▶│ Storage  │              │
│  │(ကောက်ယူ)   │    │(လုပ်ဆောင်) │    │(သိမ်းဆည်း) │              │
│  └──────────┘    └──────────┘    └──────────┘              │
│       │               │               │                     │
│   Sensors         Transform        Database                 │
│   PLC/SCADA       Clean            Data Lake                │
│   IoT Gateway     Feature Eng      Time-Series DB           │
│                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │  Model   │    │  Model   │    │   API    │              │
│  │ Training │───▶│ Serving  │───▶│ Gateway  │              │
│  │(လေ့ကျင့်)   │    │(ထုတ်ပေး)   │    │(ဝန်ဆောင်) │              │
│  └──────────┘    └──────────┘    └──────────┘              │
│       │               │               │                     │
│   ML Pipeline     Model Store      Dashboard                │
│   Feature Store   A/B Testing      Mobile App               │
│   Experiment      Monitoring       Alerts                   │
└─────────────────────────────────────────────────────────────┘
```

---

## Data Collection Layer

### Streaming Data Collection

```python
import asyncio
import websockets
import json

class SensorDataCollector:
    def __init__(self, mqtt_broker, topics):
        self.mqtt_broker = mqtt_broker
        self.topics = topics
        self.buffer = []
        self.buffer_size = 1000

    async def collect_stream(self):
        """Streaming data collection"""
        import paho.mqtt.client as mqtt

        client = mqtt.Client()
        client.on_message = self._on_message
        client.connect(self.mqtt_broker)
        client.subscribe(self.topics)
        client.loop_start()

    def _on_message(self, client, userdata, msg):
        """Message handler"""
        data = json.loads(msg.payload.decode())
        data['timestamp'] = pd.Timestamp.now()
        data['topic'] = msg.topic

        self.buffer.append(data)

        if len(self.buffer) >= self.buffer_size:
            self._flush_buffer()

    def _flush_buffer(self):
        """Buffer ကို storage သို့ ပို့ခြင်း"""
        df = pd.DataFrame(self.buffer)
        # Write to database
        self.buffer = []
```

### Batch Data Collection

```python
class BatchDataCollector:
    def __init__(self, source_dir, pattern='*.csv'):
        self.source_dir = source_dir
        self.pattern = pattern

    def collect_batch(self):
        """Batch data collection"""
        files = glob.glob(os.path.join(self.source_dir, self.pattern))
        dfs = []
        for file in files:
            df = pd.read_csv(file)
            df['source_file'] = os.path.basename(file)
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True)
```

---

## Data Processing Layer

### Stream Processing

```python
from collections import deque
import numpy as np

class StreamProcessor:
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.windows = {}

    def process(self, sensor_id, value, timestamp):
        """Real-time stream processing"""
        if sensor_id not in self.windows:
            self.windows[sensor_id] = deque(maxlen=self.window_size)

        self.windows[sensor_id].append(value)

        if len(self.windows[sensor_id]) >= self.window_size:
            features = self._extract_features(list(self.windows[sensor_id]))
            return {
                'sensor_id': sensor_id,
                'timestamp': timestamp,
                'features': features
            }
        return None

    def _extract_features(self, window):
        """Real-time feature extraction"""
        return {
            'mean': np.mean(window),
            'std': np.std(window),
            'min': np.min(window),
            'max': np.max(window),
            'rms': np.sqrt(np.mean(np.array(window)**2))
        }
```

### Feature Store

```python
class FeatureStore:
    def __init__(self, storage_path):
        self.storage_path = storage_path
        self.features = {}

    def store_features(self, entity_id, features, timestamp):
        """Features သိမ်းဆည်းခြင်း"""
        if entity_id not in self.features:
            self.features[entity_id] = []

        self.features[entity_id].append({
            'timestamp': timestamp,
            **features
        })

    def get_features(self, entity_id, start_time=None, end_time=None):
        """Features ပြန်ထုတ်ခြင်း"""
        if entity_id not in self.features:
            return []

        features = self.features[entity_id]
        if start_time:
            features = [f for f in features if f['timestamp'] >= start_time]
        if end_time:
            features = [f for f in features if f['timestamp'] <= end_time]

        return features

    def get_latest_features(self, entity_id):
        """နောက်ဆုံး features"""
        if entity_id in self.features and self.features[entity_id]:
            return self.features[entity_id][-1]
        return None
```

---

## Data Storage Layer

### Time-Series Database (InfluxDB)

```python
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

class TimeSeriesStorage:
    def __init__(self, url, token, org, bucket):
        self.client = InfluxDBClient(url=url, token=token, org=org)
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self.bucket = bucket
        self.org = org

    def write_sensor_data(self, measurement, tags, fields, timestamp):
        """Sensor data write ခြင်း"""
        point = Point(measurement)
        for key, value in tags.items():
            point = point.tag(key, value)
        for key, value in fields.items():
            point = point.field(key, value)
        point = point.time(timestamp)

        self.write_api.write(bucket=self.bucket, record=point)

    def query_data(self, query):
        """Data query ခြင်း"""
        query_api = self.client.query_api()
        tables = query_api.query(query, org=self.org)
        return tables
```

### Data Lake

```python
import pyarrow as pa
import pyarrow.parquet as pq

class DataLake:
    def __init__(self, base_path):
        self.base_path = base_path

    def write_partitioned(self, df, partition_cols):
        """Partitioned data write ခြင်း"""
        table = pa.Table.from_pandas(df)
        pq.write_to_dataset(
            table,
            root_path=self.base_path,
            partition_cols=partition_cols
        )

    def read_partitioned(self, filters=None):
        """Partitioned data read ခြင်း"""
        dataset = pq.ParquetDataset(
            self.base_path,
            filters=filters
        )
        return dataset.read().to_pandas()
```

---

## Model Serving Layer

### Model Registry

```python
import mlflow
import mlflow.sklearn

class ModelRegistry:
    def __init__(self, tracking_uri):
        mlflow.set_tracking_uri(tracking_uri)

    def log_model(self, model, model_name, metrics, params):
        """Model log ခြင်း"""
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, model_name)

    def load_model(self, model_name, version='latest'):
        """Model load ခြင်း"""
        model_uri = f"models:/{model_name}/{version}"
        return mlflow.sklearn.load_model(model_uri)
```

### Model Serving API

```python
from fastapi import FastAPI
import uvicorn

app = FastAPI()

class ModelServer:
    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor

    @app.post("/predict")
    async def predict(self, data: dict):
        """Prediction endpoint"""
        features = self.preprocessor.transform(data)
        prediction = self.model.predict(features)
        return {"prediction": prediction.tolist()}

    @app.post("/predict_batch")
    async def predict_batch(self, data: list):
        """Batch prediction endpoint"""
        features = self.preprocessor.transform_batch(data)
        predictions = self.model.predict(features)
        return {"predictions": predictions.tolist()}
```

---

## Monitoring & Alerting

```python
class PipelineMonitor:
    def __init__(self):
        self.metrics = {}
        self.alerts = []

    def track_metric(self, name, value, timestamp):
        """Metric tracking"""
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append({
            'value': value,
            'timestamp': timestamp
        })

    def check_alerts(self, rules):
        """Alert rule စစ်ဆေးခြင်း"""
        for rule in rules:
            metric_name = rule['metric']
            threshold = rule['threshold']
            operator = rule['operator']

            if metric_name in self.metrics:
                latest = self.metrics[metric_name][-1]['value']

                if operator == '>' and latest > threshold:
                    self.alerts.append({
                        'metric': metric_name,
                        'value': latest,
                        'threshold': threshold,
                        'timestamp': pd.Timestamp.now()
                    })
```

---

## Complete Pipeline Example

```python
class IndustrialDataPipeline:
    def __init__(self):
        self.collector = SensorDataCollector('mqtt://localhost', ['sensors/#'])
        self.processor = StreamProcessor(window_size=100)
        self.feature_store = FeatureStore('/data/features')
        self.storage = TimeSeriesStorage('http://localhost:8086', 'token', 'org', 'iot')
        self.monitor = PipelineMonitor()

    async def run(self):
        """Pipeline run ခြင်း"""
        await self.collector.collect_stream()

    def process_message(self, sensor_id, value, timestamp):
        """Message processing"""
        # 1. Real-time processing
        result = self.processor.process(sensor_id, value, timestamp)

        if result:
            # 2. Store features
            self.feature_store.store_features(
                sensor_id, result['features'], timestamp
            )

            # 3. Write to time-series DB
            self.storage.write_sensor_data(
                'sensor_data',
                {'sensor_id': sensor_id},
                result['features'],
                timestamp
            )

            # 4. Check alerts
            self.monitor.track_metric(f'{sensor_id}_mean',
                                      result['features']['mean'],
                                      timestamp)
```

---

## လေ့ကျင့်ခန်း

1. Stream processor တစ်ခု တည်ဆောက်ပြီး sensor data လုပ်ဆောင်ပါ
2. Feature store implement လုပ်ပါ
3. Time-series database (InfluxDB) ဖြင့် data storage တည်ဆောက်ပါ

---

**နောက်အခန်း:** [Edge Deployment နှင့် Production Systems](./04-edge-deployment.md)
