# 📊 အခန်း (၂) - Dataset အမျိုးအစားများ အသေးစိတ်

## Dataset Classification Framework

Industrial dataset များကို အဓိက အုပ်စု ၃ ခုဖြင့် ခွဲခြားနိုင်သည်။

---

## 1. Task-based Classification

### Anomaly Detection (ပုံမှန်မဟုတ်သော အရာ ရှာဖွေခြင်း)

ပုံမှန်မဟုတ်သော pattern များကို ရှာဖွေခြင်း

**သက်ဆိုင်သော Datasets:**

| Dataset | Domain | Data Type |
|---------|--------|-----------|
| **MVTec AD** | Industrial inspection | Image |
| **MVTec AD 2** | Domain shift | Image |
| **MVTec LOCO AD** | Logical anomalies | Image |
| **BTAD** | Surface defects | Image |
| **MPDD / MPDD2** | Metal parts | Image |
| **HSS-IAD** | Subtle defects | Image |
| **Eyecandies** | Conveyor belt | Image + Depth |
| **BATADAL** | Water SCADA | Time-Series |
| **High Storage System** | Conveyor belts | Time-Series |

### Predictive Maintenance (ကြိုတင် ထိန်းသိမ်းခြင်း)

စက်ပစ္စည်း ချို့ယွင်းမှုကို ကြိုတင်ခန့်မှန်းခြင်း

**သက်ဆိုင်သော Datasets:**

| Dataset | Component | Data Type |
|---------|-----------|-----------|
| **C-MAPSS / CMAPSS** | Aircraft engine | Time-Series |
| **NASA Bearing** | Bearings | Time-Series |
| **FEMTO (PRONOSTIA)** | Bearings | Time-Series |
| **AI4I 2020** | General machinery | Multivariate |
| **Asset Failure** | General assets | Time-Series |
| **IoT-Integrated** | Industrial sensors | Time-Series |

### Fault Detection / Diagnosis (ချို့ယွင်းမှု ရှာဖွေခြင်း)

ချို့ယွင်းမှုကို ရှာဖွေပြီး အမျိုးအစား ခွဲခြားခြင်း

**သက်ဆိုင်သော Datasets:**

| Dataset | Component | Data Type |
|---------|-----------|-----------|
| **CWRU Bearing** | Bearings | Time-Series |
| **Paderborn University Bearing** | Bearings | Time-Series |
| **APS Failure (Scania)** | Trucks | Multivariate |
| **Gearbox Fault** | Gearbox | Multivariate |
| **Diesel Engine Faults** | Engines | Time-Series |
| **CNC Mill Tool Wear** | Tools | Time-Series |
| **Industrial Fault Detection** | IoT sensors | Multivariate |

### Quality Control (အရည်အသွေး ထိန်းချုပ်ခြင်း)

ထုတ်ကုန် အရည်အသွေး စစ်ဆေးခြင်း

**သက်ဆိုင်သော Datasets:**

| Dataset | Product | Data Type |
|---------|---------|-----------|
| **Bosch Production Line** | Assembly line | Tabular |
| **Casting Product Images** | Cast parts | Image |
| **GC10-DET** | Metal surface | Image |
| **NEU Surface Defect** | Steel strip | Image |
| **Magnetic Tile Defect** | Magnetic tiles | Image |
| **KolektorSDD** | Industrial parts | Image |
| **Large Scale Wood Defects** | Wood surface | Image |

---

## 2. Data Type Classification

### Time-Series Data

```
Timestamp         Temp    Vibration   Pressure
2024-01-01 00:00  25.3    0.12        101.3
2024-01-01 00:01  25.5    0.15        101.2
2024-01-01 00:02  25.8    0.18        101.1
...
```

**ဥပမာ Datasets:**
- CWRU Bearing Data
- Electricity Load Diagrams
- Beijing PM2.5 Data
- Oil Well Data

### Image Data

```
┌─────────────┐
│  640×480    │
│  RGB Image  │
│  + Label    │
│  + Mask     │
└─────────────┘
```

**ဥပမာ Datasets:**
- MVTec AD (15 categories)
- NEU Surface Defect (6 defect types)
- Concrete Crack Images
- Bridge Crack Dataset

### Tabular/Multivariate Data

```
Feature1  Feature2  Feature3  ...  Target
12.5      0.8       101.3     ...  Normal
15.2      1.2       98.7      ...  Fault
```

**ဥပမာ Datasets:**
- Bosch Production Line
- Car Evaluation
- Mercedes-Benz Manufacturing
- Parts Manufacturing

### Audio Data

```
┌─────────────┐
│  WAV/MP3    │
│  16kHz      │
│  Mono       │
│  + Label    │
└─────────────┘
```

**ဥပမာ Datasets:**
- MIMII Dataset
- MIMII DG

---

## 3. Domain Classification

### Manufacturing (ထုတ်လုပ်ရေး)

| Dataset | Use Case | Size |
|---------|----------|------|
| Bosch Production Line | Quality control | Large |
| CNC Mill Tool Wear | Tool monitoring | Medium |
| Mercedes-Benz | Manufacturing optimization | Medium |
| Manufacturing Defects | Defect detection | Small |
| Predicting Manufacturing Defects | Defect prediction | Medium |

### Energy (စွမ်းအင်)

| Dataset | Use Case | Size |
|---------|----------|------|
| Combined Cycle Power Plant | Output prediction | Medium |
| Electricity Load Diagrams | Consumption | Large |
| Electrical Grid Stability | Grid stability | Medium |
| Energy Efficiency | Building energy | Medium |
| Power Consumption Tetouan | Distribution | Medium |

### Oil & Gas (ရေနံနှင့် သဘာဝဓာတ်ငွေ့)

| Dataset | Use Case | Size |
|---------|----------|------|
| 3W | Well monitoring | Large |
| Oil Well | Production | Medium |
| Brent Oil Prices | Price forecasting | Large |
| Athabasca Oil Sands | Exploration | Medium |
| ManyWells | Flow simulation | Large |

### Rotating Machinery (လည်ပတ်စက်ပစ္စည်း)

| Dataset | Use Case | Size |
|---------|----------|------|
| CWRU Bearing | Fault diagnosis | Medium |
| NASA Bearing | Prognostics | Medium |
| FEMTO (PRONOSTIA) | RUL prediction | Medium |
| Paderborn University | Fault diagnosis | Large |
| C-MAPSS / CMAPSS | Engine health | Medium |

### Chemical Process (ဓာတု ဖြစ်စဉ်)

| Dataset | Use Case | Size |
|---------|----------|------|
| Tennessee Eastman | Anomaly detection | Large |
| DAMADICS | Actuator faults | Medium |
| IndPenSim | Fermentation | Large |
| Chemical Composition | Material analysis | Medium |

---

## Dataset Selection Guide

| သင့် Task | အကြံပြု Dataset | အကြောင်းပြချက် |
|-----------|-----------------|-----------------|
| Image anomaly detection | MVTec AD | Standard benchmark |
| Bearing fault diagnosis | CWRU Bearing | Well-documented |
| RUL prediction | CMAPSS Jet Engine | Classic benchmark |
| Manufacturing quality | Bosch Production Line | Real production data |
| Time-series analysis | Electricity Load Diagrams | Long time-series |
| Process control | Tennessee Eastman | Industry standard |

---

## လေ့ကျင့်ခန်း

1. Dataset classification framework ၃ ခုကို ရှင်းပြပါ
2. သင့်စိတ်ဝင်စားသော domain အတွက် dataset ၅ ခု စာရင်းပြုပါ
3. Time-series နှင့် Image dataset တို့၏ ကွာခြားချက်များကို ဇယားဖြင့် နှိုင်းယှဉ်ပါ

---

**နောက်အခန်း:** [Data Loading နှင့် Basic Analysis](./03-data-loading.md)
