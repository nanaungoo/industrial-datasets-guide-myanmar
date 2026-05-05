# 📖 အခန်း (၁) - Industrial Data ဆိုတာ ဘာလဲ

## Industrial Data အဓိပ္ပာယ်

**Industrial Data** ဆိုသည်မှာ စက်မှုလုပ်ငန်းများမှ ထုတ်လုပ်သော data ဖြစ်ပြီး၊ sensor readings, machine logs, production metrics, quality measurements စသည်တို့ ပါဝင်သည်။

---

## Industrial Data ၏ အဓိက အစိတ်အပိုင်းများ

```
┌─────────────────────────────────────────────────┐
│              Industrial Data Sources             │
├─────────────────────────────────────────────────┤
│                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐      │
│  │ Sensors  │  │ Machines │  │ Operators│      │
│  │ (တိုင်းတာ) │  │ (စက်များ) │  │ (လုပ်သား) │      │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘      │
│       │              │              │            │
│       └──────────────┼──────────────┘            │
│                      │                           │
│               ┌──────┴──────┐                    │
│               │  Data Lake  │                    │
│               │ (ဒေတာ သိုလှောင်) │                    │
│               └──────┬──────┘                    │
│                      │                           │
│         ┌────────────┼────────────┐              │
│         │            │            │              │
│    ┌────┴────┐ ┌────┴────┐ ┌────┴────┐         │
│    │Analysis │ │ ML/AI   │ │Dashboard│         │
│    │(ခွဲခြမ်း)  │ │(ခန့်မှန်း) │ │ (ပြသ)   │         │
│    └─────────┘ └─────────┘ └─────────┘         │
└─────────────────────────────────────────────────┘
```

---

## Industrial Data အမျိုးအစားများ

### 1. Time-Series Data (အချိန်စီးရီး ဒေတာ)

အချိန်နှင့်အမျှ ပြောင်းလဲသော ဒေတာများ

**ဥပမာများ:**
- Bearing vibration data
- Temperature sensor readings
- Power consumption data
- Oil well production data

**သက်ဆိုင်သော Datasets:**
- **CWRU Bearing Data** - Bearing faults, vibration analysis
- **Beijing PM2.5 Data** - Air pollution time-series
- **Electricity Load Diagrams** - Energy consumption

### 2. Multivariate Data (အမျိုးစုံ ဒေတာ)

Variable များစွာ ပါဝင်သော ဒေတာ

**ဥပမာများ:**
- Machine sensor arrays
- Process parameters
- Environmental measurements

**သက်ဆိုင်သော Datasets:**
- **Bosch Production Line Performance** - Manufacturing sensors
- **Combined Cycle Power Plant** - Energy output prediction
- **APS Failure at Scania Trucks** - Component failure

### 3. Image Data (ပုံရိပ် ဒေတာ)

Industrial inspection အတွက် image data

**ဥပမာများ:**
- Surface defect images
- Product quality inspection
- Satellite imagery

**သက်ဆိုင်သော Datasets:**
- **MVTec Anomaly Detection** - Industrial inspection images
- **NEU Surface Defect Dataset** - Steel surface defects
- **Casting Product Images** - Quality inspection

### 4. Audio Data (အသံ ဒေတာ)

စက်ပစ္စည်းများမှ ထွက်သော အသံ data

**ဥပမာများ:**
- Machine sound monitoring
- Acoustic condition monitoring

**သက်ဆိုင်သော Datasets:**
- **MIMII Dataset** - Malfunctioning machine sound
- **MIMII DG** - Domain generalization sound

---

## Industry Domains

### Manufacturing (ထုတ်လုပ်ရေး)

| Use Case | Dataset |
|----------|---------|
| Quality Control | Bosch Production Line |
| Defect Detection | MVTec AD, NEU Surface Defect |
| Tool Wear | CNC Mill Tool Wear, Milling |
| Cost Estimation | Manufacturing Cost |

### Energy (စွမ်းအင်)

| Use Case | Dataset |
|----------|---------|
| Power Prediction | Combined Cycle Power Plant |
| Consumption | Electricity Load Diagrams |
| Grid Stability | Electrical Grid Stability |
| Renewable | Defective Solar Cells |

### Oil & Gas (ရေနံနှင့် သဘာဝဓာတ်ငွေ့)

| Use Case | Dataset |
|----------|---------|
| Well Monitoring | Oil Well, 3W |
| Production | Oil and Gas, OECD Crude Oil |
| Price Forecasting | Brent Oil Prices |
| Exploration | Athabasca Oil Sands |

### Rotating Machinery (လည်ပတ်စက်ပစ္စည်း)

| Use Case | Dataset |
|----------|---------|
| Bearing Fault | CWRU, NASA Bearing, FEMTO |
| Engine Health | C-MAPSS, CMAPSS Jet Engine |
| Gearbox | Gearbox Fault Detection |
| Motor | Paderborn University Bearing |

---

## Data Characteristics

| Characteristic | ရှင်းလင်းချက် |
|---------------|--------------|
| **Real** | စစ်မှန်သော industrial data |
| **Synthetic** | Simulation ဖြင့် ဖန်တီးထားသော data |
| **Multivariate** | Variable များစွာ ပါဝင်ခြင်း |
| **Time-Series** | အချိန်နှင့် စီထားခြင်း |
| **Imbalanced** | Class အချိုးမညီခြင်း |
| **High Dimensionality** | Feature များစွာ ပါဝင်ခြင်း |

---

## လေ့ကျင့်ခန်း (Exercise)

1. Industrial Data ဆိုတာ ဘာလဲ သင့်စကားဖြင့် ရှင်းပြပါ
2. Data type ၄ မျိုးကို စာရင်းပြုပြီး ဥပမာ ပေးပါ
3. သင်စိတ်ဝင်စားသော industry domain တစ်ခုကို ရွေးပြီး dataset ၃ ခု ရှာပါ

---

**နောက်အခန်း:** [Dataset အမျိုးအစားများ အသေးစိတ်](./02-dataset-types.md)
