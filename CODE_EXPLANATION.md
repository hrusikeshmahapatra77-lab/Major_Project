# 💻 Code Explanation

A comprehensive walkthrough of the AMR system codebase — backend and frontend.

---

## Table of Contents

1. [Backend Code Structure](#backend-code-structure)
2. [Dataset Loading](#dataset-loading)
3. [Channel Models](#channel-models)
4. [Feature Extraction (43 Features)](#feature-extraction-43-features)
5. [Binary PSO Feature Selection](#binary-pso-feature-selection)
6. [Training Pipeline](#training-pipeline)
7. [Classification (Inference)](#classification-inference)
8. [API Endpoints](#api-endpoints)
9. [Frontend Code Structure](#frontend-code-structure)
10. [Frontend Components](#frontend-components)

---

## Backend Code Structure

```python
# File: backend/main.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import os
import pickle
import threading
import uvicorn
```

### Import Explanations

- **FastAPI / HTTPException / CORSMiddleware**: Web framework with CORS for frontend communication
- **FileResponse**: Serves the backend-generated accuracy plot image
- **Pydantic BaseModel**: Request/response validation and serialization
- **scikit-learn**: Machine learning library — RF, SVM, metrics, preprocessing, cross-validation
- **matplotlib**: Generates accuracy comparison bar plots server-side
- **pickle / threading**: Model persistence and background training

### Global State & Thread Safety

```python
X_test_global    = None      # Test features (for confusion matrix endpoint)
y_test_global    = None      # Test labels
models           = {}        # {"rf": RandomForest, "svm": SVC}
label_encoder    = None      # LabelEncoder for modulation names
accuracy_results = {}        # {"RF": 0.85, "SVM": 0.83, "ENSEMBLE": 0.87}
ensemble_w       = {"rf": 0.5, "svm": 0.5}  # Accuracy-weighted fusion coefficients
feature_mask     = None      # Boolean array — PSO-selected features
scaler           = None      # StandardScaler fitted during training
cached_signals   = None      # Cached dataset (loaded once)
cached_labels    = None

dataset_lock  = threading.Lock()   # Protects dataset loading
training_lock = threading.Lock()   # Protects training_status dict
model_lock    = threading.Lock()   # Protects all model artifacts
```

**Why three locks?**

- `dataset_lock`: The RML2016.10a dataset is ~640 MB. This ensures it's loaded exactly once, even if multiple requests arrive simultaneously.
- `training_lock`: Training runs in a background thread. This lock protects the `training_status` dictionary that the frontend polls.
- `model_lock`: During training, new model artifacts (scaler, feature_mask, models, etc.) are committed atomically so that concurrent `/classify` requests always see a consistent set.

---

## Dataset Loading

```python
class DatasetLoader:
    @staticmethod
    def load_radioml(path: str):
        with open(path, "rb") as f:
            dataset = pickle.load(f, encoding="latin1")

        X, Y = [], []
        for (mod, snr), signals in dataset.items():
            for signal in signals:
                X.append(signal)
                Y.append((str(mod), int(snr)))

        X = np.array(X)
        complex_signals = X[:, 0, :] + 1j * X[:, 1, :]
        return complex_signals, Y
```

**RML2016.10a Format:**

The dataset is a Python dict: `{(modulation_name, snr_db): ndarray(N, 2, 128)}`.

- **Keys**: `(str, int)` tuples like `("QPSK", 10)`
- **Values**: Arrays of shape `(N, 2, 128)` — N signals, 2 channels (I/Q), 128 samples each
- `X[:, 0, :]` is the in-phase (I) component, `X[:, 1, :]` is quadrature (Q)
- Combined into complex: `I + jQ`

**Lazy loading with `get_dataset()`:** The dataset is loaded once on first access and cached globally, protected by `dataset_lock`.

---

## Channel Models

```python
class Channel:
    @staticmethod
    def add_awgn(signal, snr_db):
        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear   = 10 ** (snr_db / 10)
        noise_power  = signal_power / snr_linear
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )
        return signal + noise

    @staticmethod
    def rayleigh_fading(signal, snr_db):
        h = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
        return Channel.add_awgn(h * signal, snr_db)
```

### AWGN Channel

1. **Signal power**: P_s = mean(|signal|²)
2. **SNR conversion**: SNR_linear = 10^(SNR_dB / 10)
3. **Noise power**: P_n = P_s / SNR_linear
4. **Complex noise**: Split power equally between I and Q: each gets P_n/2 variance
5. **Output**: signal + noise

### Block Rayleigh Fading

Uses a **single complex coefficient** per frame (block fading model):

- `h = (randn() + j·randn()) / √2` — one scalar for the entire signal
- Multiplies the entire signal by h, then adds AWGN
- **Why block fading?** This is the standard model for narrowband channels (cognitive radio, military comms). With power normalization before feature extraction, the amplitude scaling is removed; taking |cumulants| removes the phase rotation — so features become naturally fading-invariant.

**Note:** The old system used per-sample Rayleigh fading (`randn(len(signal))`), which is physically unrealistic for narrowband signals and much harder to compensate for.

---

## Feature Extraction (43 Features)

This is the core of the system. The `CumulantExtractor.extract_hocs()` method extracts 43 features organized into groups:

### Helper Functions

```python
def _amp_entropy(amp, bins=30):
    """Shannon entropy of the amplitude histogram.
    QAM64 has more distinct amplitude levels → higher entropy than QAM16."""
    hist, _ = np.histogram(amp, bins=bins, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log(hist + 1e-10)))

def _kurtosis(x):
    """Excess kurtosis — different for 4-level (QAM16) vs 8-level (QAM64) per axis."""
    m = np.mean(x)
    s = np.std(x) + 1e-10
    return float(np.mean(((x - m) / s) ** 4) - 3.0)

def _spectral_bandwidth_90(spectrum):
    """Fraction of frequency bins holding 90% of total spectral energy.
    WBFM → wide (high), AM-DSB → narrow (low)."""
    energy = spectrum ** 2
    sorted_energy = np.sort(energy)[::-1]
    cumulative = np.cumsum(sorted_energy) / (np.sum(sorted_energy) + 1e-10)
    k90 = int(np.searchsorted(cumulative, 0.9)) + 1
    return float(k90 / len(spectrum))

def _constellation_density_2d(signal, bins=20):
    """Count occupied bins in a 2D IQ histogram.
    QAM64 fills more bins (denser constellation) than QAM16."""
    iq = signal / (np.max(np.abs(signal)) + 1e-10)
    hist, _, _ = np.histogram2d(np.real(iq), np.imag(iq), bins=bins)
    return float(np.sum(hist > 0))
```

### Moment Computation

```python
class CumulantExtractor:
    @staticmethod
    def compute_moment(signal, p, q):
        return np.mean(signal ** (p - q) * np.conj(signal) ** q)
```

**Mathematical definition:** m_pq = E[z^(p-q) · z*^q]

Moments computed: m₂₀, m₂₁, m₂₂, m₄₀, m₄₁, m₄₂, m₄₃, m₆₀, m₆₁, m₆₂, m₆₃

### Cumulant Formulas (C₁–C₉)

```python
c1  = m20
c2  = m21
c3  = m40 - 3 * (m20 ** 2)
c4  = m41 - 3 * m21 * m20
c5  = m42 - |m20|² - 2 * (m21 ** 2)
c6  = m60 - 15 * m40 * m20 + 30 * (m20 ** 3)
c7  = m61 - 5 * m21 * m40 - 10 * m20 * m41 + 30 * (m20²) * m21
c8  = m62 - 6 * m20 * m42 - 8 * m21 * m41 - m22 * m40
      + 6 * (m20²) * m22 + 24 * (m21²) * m20
c9  = m63 - 9 * m42 * m21 - 3 * m20 * m43 - 3 * m22 * m41
      + 12 * (m21³) + 18 * m20 * m22 * m21
```

**Key properties:**
- Cumulants of order ≥ 3 are **blind to Gaussian noise** (Gaussian cumulants are zero)
- Different modulation schemes have **unique cumulant signatures**
- Taking |Cₖ| removes phase rotation caused by fading

### Complete 43-Feature Vector

The feature vector concatenates 9 |cumulants| + 34 extra features:

| # | Feature | Purpose |
|---|---------|---------|
| 1–9 | \|C₁\|, \|C₂\|, …, \|C₉\| | Core modulation discriminators |
| 10–15 | Amplitude mean, std, max, min; Phase mean, std | Basic signal statistics |
| 16–19 | Inst. frequency mean, std, max, min | Separates FSK family (CPFSK, GFSK) |
| 20–22 | Spectral CV, peak ratio, concentration ratio | Separates QAM orders and AM vs FM |
| 23–26 | Real std, Imag std, Real mean, Imag mean | I/Q balance and constellation shape |
| 27–28 | Power P25, P75 | Power distribution |
| 29–30 | \|R_xx(1)\|, \|R_xx(2)\| | Autocorrelation — captures periodicity |
| 31 | Normalized 4th moment of envelope | E[\|x\|⁴] / E[\|x\|²]² |
| 32 | Amplitude entropy | QAM64 > QAM16 (more amplitude levels) |
| 33–34 | Kurtosis of I, Kurtosis of Q | QAM16 has 4 levels/axis, QAM64 has 8 |
| 35 | Spectral bandwidth (90% energy) | WBFM wide, AM-DSB narrow |
| 36 | Amplitude CV (std/mean) | Envelope variation |
| 37 | Phase discontinuity rate | Fraction of jumps > π/4 |
| 38 | Sideband asymmetry | AM-SSB vs AM-DSB |
| 39 | 2D constellation density | Occupied IQ bins |
| 40 | PAPR | Peak-to-average power ratio |
| 41 | Amplitude clustering | Number of significant amplitude bins |
| 42 | 4th-power phase concentration | PSK order detector (QPSK ≈ 1.0, 8PSK ≈ 0) |
| 43 | Amplitude index of dispersion | Var(\|x\|) / E[\|x\|], QAM64 > QAM16 |

**Power normalization** is applied before feature extraction:
```python
signal = signal / (np.sqrt(np.mean(np.abs(signal)**2)) + 1e-8)
```
This ensures features are amplitude-invariant, which is critical for fading channels.

---

## Binary PSO Feature Selection

```python
class BinaryPSOFeatureSelector:
    def __init__(self, n_particles=10, iterations=10, min_features=8):
        ...
```

### Why Binary PSO?

The previous system used a Genetic Algorithm to optimize **continuous feature weights**. This was replaced with Binary PSO because:

1. **Direct optimization**: PSO maximizes cross-validation accuracy directly, not a proxy metric (Fisher's criterion)
2. **Interpretable**: Selected features are binary (include/exclude), not weighted
3. **More effective**: GA+PSO continuous weighting actually reduced accuracy in testing (71.1% → 70.9%)

### Algorithm

Each particle is a **binary vector** of length 43 (one bit per feature):

1. **Initialize**: Random positions via sigmoid transfer function
2. **Fitness evaluation**: 3-fold stratified CV accuracy of a fast RF classifier, minus a parsimony penalty (0.5% × feature ratio)
3. **Velocity update**: Standard PSO with w=0.7, c1=c2=1.5
4. **Position update**: Sigmoid transfer function converts continuous velocity to binary position
5. **Minimum features**: Enforce at least 8 features selected per particle

```python
# Velocity update
vel[i] = w * vel[i] + c1 * r1 * (pbest[i] - pos[i]) + c2 * r2 * (gbest - pos[i])
vel[i] = clip(vel[i], -4, 4)   # velocity clamping

# Binary position update
prob = sigmoid(vel[i])
pos[i] = (prob > random()) → 0 or 1
```

**Output**: A boolean mask of shape (43,) — True for selected features.

**Typical result**: PSO selects ~25–35 out of 43 features with best CV accuracy ~70–75%.

---

## Training Pipeline

The `run_training()` function orchestrates the entire training process in a background thread:

### Stage 1: Dataset Loading (10%)
- Load RML2016.10a via `get_dataset()` (cached after first load)

### Stage 2: Double-Stratified Sampling (20%)
- Filter dataset to requested SNR range (default: [-6, 18] dB)
- Sample balanced by **both** modulation class **and** SNR level
- Low-SNR oversampling: 2.5× at SNR ≤ 0 dB, 1.5× at SNR ≤ 5 dB
- Cap to requested budget (default: 20,000 samples)

### Stage 3: Rayleigh Data Augmentation (35%)
- Create faded copies of 20% of training samples
- Random SNR from 0–18 dB per augmented sample
- Teaches model that block fading doesn't change fundamental features

### Stage 4: Feature Extraction (40%)
- Power-normalize each signal
- Extract 43 features via `CumulantExtractor.extract_hocs()`
- Apply `StandardScaler.fit_transform()`

### Stage 5: PSO Feature Selection (50%)
- Run `BinaryPSOFeatureSelector.optimize()` (15 particles, 10 iterations)
- Apply feature mask to reduce dimensionality

### Stage 6: Model Training (70%)
- **80/20 stratified train/test split**
- **Random Forest**: 500 trees, max_depth=30, min_samples_split=3, class_weight="balanced"
- **SVM**: RBF kernel, C=100, gamma="scale", class_weight="balanced" (capped at 18,000 samples for speed)

### Stage 7: Evaluation (85%)
- Compute individual RF and SVM accuracy
- Compute accuracy-weighted ensemble weights: w_RF = acc_RF / (acc_RF + acc_SVM)
- Combine probabilities: P_ens = w_RF · P_RF + w_SVM · P_SVM
- Compute ensemble accuracy

### Stage 8: Persist & Complete (100%)
- Save all artifacts to `models.pkl` (v2 format: models, encoder, mask, scaler, test data, accuracy, weights, version tag)
- Atomic file replacement via `models.tmp.pkl` → `models.pkl`
- Generate accuracy bar plot

---

## Classification (Inference)

The `/classify` endpoint performs thread-safe inference:

### Step 1: Snapshot Model State
```python
with model_lock:
    cur_scaler       = scaler
    cur_feature_mask = feature_mask.copy()
    cur_models       = models
    cur_encoder      = label_encoder
    cur_ens_w        = dict(ensemble_w)
```

### Step 2: Feature Extraction
- Power-normalize the input signal
- Extract 43 features (same pipeline as training)
- Apply `cur_scaler.transform()` and PSO feature mask

### Step 3: Individual Predictions
- **RF**: `predict_proba()` → predicted class, confidence
- **SVM**: `predict_proba()` → predicted class, confidence

### Step 4: Decision Logic
```
IF RF and SVM agree AND max(conf_RF, conf_SVM) > 65%:
    → Use the agreed prediction (strong agreement)
ELSE:
    → Use accuracy-weighted ensemble fusion
```

### Step 5: Confidence Status
- **CONFIDENT**: final confidence ≥ 65%
- **LOW_CONFIDENCE**: final confidence < 65% → show top-2 alternative

### Response
```json
{
  "final_prediction": "QPSK",
  "final_confidence": 0.92,
  "confidence_status": "CONFIDENT",
  "vote_method": "agreement (RF & SVM agree)",
  "top_2": [
    {"prediction": "QPSK", "confidence": 0.92},
    {"prediction": "8PSK", "confidence": 0.05}
  ],
  "results": {
    "RF": {"prediction": "QPSK", "confidence": 0.89},
    "SVM": {"prediction": "QPSK", "confidence": 0.94},
    "ENSEMBLE": {"prediction": "QPSK", "confidence": 0.92}
  },
  "model_accuracy": {"RF": 0.85, "SVM": 0.83, "ENSEMBLE": 0.87}
}
```

---

## API Endpoints

### Root Endpoint

```python
@app.get("/")
def read_root():
    return {"message": "AMR System API", "status": "active"}
```

### Modulation Types

```python
@app.get("/modulation_types")
def get_modulation_types():
    _, labels = get_dataset()
    unique_mods = sorted(set(str(m) for m, _ in labels))
    return {"types": unique_mods}
```

Dynamically returns all modulation types present in the dataset.

### Get Sample

```python
@app.post("/get_sample")
def get_sample(request: SignalRequest):
```

Fetches a real signal from the dataset (at max available SNR), applies the requested channel model (AWGN or Rayleigh) at the requested SNR, and returns up to `num_samples` I/Q points.

### Train Classifier

```python
@app.post("/train_classifier")
def train_classifier(request: TrainingRequest):
```

Spawns a background `threading.Thread` for `run_training()`. Returns immediately with a confirmation message. Frontend polls `/training_status` for progress.

### Training Status

```python
@app.get("/training_status")
def get_training_status():
```

Returns the current training state: `is_training`, `stage`, `progress_pct`, `message`, `error`.

### Classify

```python
@app.post("/classify")
def classify_signal(request: ClassificationRequest):
```

Thread-safe inference with confidence-aware decision logic.

### SNR Accuracy

```python
@app.post("/snr_accuracy")
def snr_accuracy(request: TrainingRequest):
```

Evaluates per-SNR accuracy for RF, SVM, and Ensemble using the trained model on fresh dataset samples.

### Confusion Matrix

```python
@app.get("/confusion_matrix")
def get_confusion_matrix():
```

Returns the ensemble confusion matrix computed on the stored test set.

### Accuracy Plot

```python
@app.get("/get_accuracy_plot")
def get_accuracy_plot():
    return FileResponse("accuracy_plot.png", media_type="image/png")
```

Serves the matplotlib-generated accuracy comparison bar chart.

---

## Frontend Code Structure

The frontend is built with:

- **Next.js 16**: React framework with App Router
- **TypeScript**: Type-safe JavaScript
- **Tailwind CSS v4**: Utility-first CSS framework
- **Recharts**: Charting library for all data visualizations
- **Lucide React**: Icon library

### Architecture

```
Next.js App
├── app/layout.tsx          — Root layout with metadata and fonts
├── app/globals.css         — Design system (glassmorphism, animations)
├── app/page.tsx            — Single-page AMR dashboard (all logic)
└── public/                 — Static assets (SVGs)
```

### Key React Concepts Used

1. **useState**: Manage all component state (signals, training, classification, analysis)
2. **useEffect**: Fetch modulation types on mount, check training status, cleanup polling
3. **useRef**: Store polling interval reference for cleanup
4. **async/await**: All API calls with proper error handling
5. **Conditional rendering**: Show/hide panels based on state

---

## Frontend Components

### State Management

```typescript
/* ── Modulation types (fetched from backend) ── */
const [modulationTypes, setModulationTypes] = useState<string[]>([]);

/* ── Get Sample state ── */
const [modulationType, setModulationType] = useState("");
const [snrDb, setSnrDb] = useState(10);
const [channelType, setChannelType] = useState("AWGN");
const [signalData, setSignalData] = useState<SignalPoint[]>([]);

/* ── Training state ── */
const [trainingSamples, setTrainingSamples] = useState(20000);
const [snrMin, setSnrMin] = useState(-6);
const [snrMax, setSnrMax] = useState(18);
const [trainingStatus, setTrainingStatus] = useState<TrainingStatus | null>(null);
const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null);

/* ── Classification state ── */
const [classification, setClassification] = useState<ClassificationResponse | null>(null);

/* ── Analysis state ── */
const [snrData, setSnrData] = useState<SNRAccuracyData | null>(null);
const [confusionMatrix, setConfusionMatrix] = useState<ConfusionMatrixData | null>(null);
const [accuracyPlotUrl, setAccuracyPlotUrl] = useState<string | null>(null);
```

### TypeScript Interfaces

```typescript
interface ClassificationResponse {
  final_prediction: string;
  final_confidence: number;
  confidence_status: "CONFIDENT" | "LOW_CONFIDENCE";
  vote_method: string;
  top_2: { prediction: string; confidence: number }[];
  results: {
    RF: ModelResult;
    SVM: ModelResult;
    ENSEMBLE: ModelResult;
  };
  model_accuracy: Record<string, number>;
}
```

### Training Polling

```typescript
const startPolling = () => {
  pollingRef.current = setInterval(async () => {
    const status = await fetch(`${API_URL}/training_status`).then(r => r.json());
    setTrainingStatus(status);
    if (!status.is_training) {
      stopPolling();
      if (status.stage === "completed") {
        setAccuracyPlotUrl(`${API_URL}/get_accuracy_plot?t=${Date.now()}`);
      }
    }
  }, 1500);
};
```

Polls every 1.5 seconds. On completion, auto-loads the accuracy plot. Cache-busted via timestamp query parameter.

### Layout

The dashboard uses a 3-column grid layout:

1. **Left column**: Train Classifier (samples, SNR range, progress)
2. **Center column**: Get Sample (modulation type, SNR slider, channel type)
3. **Right column**: Classify Signal (results with confidence)

Below the grid:
- Signal visualizations (constellation + time series)
- Analysis tools (SNR accuracy, confusion matrix, accuracy plot)
- Info cards (43 features, PSO selection, decision fusion)

---

## Summary

### Backend Architecture

```
FastAPI Server
├── DatasetLoader          (RML2016.10a pickle)
├── Channel                (AWGN + block Rayleigh)
├── CumulantExtractor      (43 multi-domain features)
├── BinaryPSOFeatureSelector (wrapper-based feature selection)
├── Training Pipeline      (RF + SVM + ensemble, background thread)
├── Classification         (confidence-aware decision fusion)
├── Model Persistence      (v2 pickle format, atomic writes)
└── 8 API Endpoints        (REST interface)
```

### Frontend Architecture

```
Next.js 16 App
├── Layout + Metadata      (SEO, fonts)
├── Design System          (glassmorphism, animations)
├── State Management       (React hooks)
├── API Integration        (fetch + polling)
├── Data Transformation    (chart data prep)
├── Signal Visualizations  (constellation, time series)
├── Training Monitor       (progress bar, stages)
├── Classification Panel   (confidence, agreement/fusion)
└── Analysis Dashboard     (SNR accuracy, confusion matrix, accuracy plot)
```

### Data Flow

```
User Input → API Request → Backend Processing → API Response → Frontend State Update → UI Render
                                ↕
                         Background Thread
                         (training only)
```

---

**For more information, see:**

- [README.md](./README.md) — System overview, setup, and API reference
- [PROCESS_FLOW.md](./PROCESS_FLOW.md) — Algorithm workflow and decision trees
- [VISUALIZATION_GUIDE.md](./VISUALIZATION_GUIDE.md) — Chart explanations and interpretation
