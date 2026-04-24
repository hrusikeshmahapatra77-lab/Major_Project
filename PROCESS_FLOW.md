# 🔄 AMR System Process Flow

This document explains the complete workflow and algorithm execution flow of the Automatic Modulation Recognition system.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Signal Sampling Flow](#signal-sampling-flow)
3. [Training Process Flow](#training-process-flow)
4. [Classification Process Flow](#classification-process-flow)
5. [Analysis Endpoints Flow](#analysis-endpoints-flow)
6. [Algorithm Details](#algorithm-details)

---

## System Overview

The AMR system operates in four main phases:

```
Phase 1: SIGNAL SAMPLING (from RML2016.10a dataset)
         ↓
Phase 2: CLASSIFIER TRAINING (RF + SVM + Ensemble, background thread)
         ↓
Phase 3: SIGNAL CLASSIFICATION (confidence-aware inference)
         ↓
Phase 4: PERFORMANCE ANALYSIS (SNR accuracy, confusion matrix)
```

---

## Signal Sampling Flow

### Step-by-Step Process

```
User Input Parameters
├── Modulation Type: selected from dataset (11 types)
├── Number of Samples: up to 128 (subset of 128-sample signal)
├── SNR (dB): -20 to +20
└── Channel Type: AWGN / Rayleigh
         ↓
┌────────────────────────────────────────┐
│  1. Dataset Lookup                     │
│  ─────────────────                     │
│  • Load RML2016.10a (cached)           │
│  • Find all signals matching the       │
│    requested modulation type           │
│  • Select at maximum available SNR     │
│  • Pick one signal randomly            │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  2. Channel Effects                    │
│  ─────────────────                     │
│  IF AWGN:                              │
│    • Calculate signal power            │
│    • Compute noise power from SNR      │
│    • Add complex Gaussian noise        │
│  IF Rayleigh:                          │
│    • Generate single fading coeff h    │
│    • Multiply entire signal by h       │
│    • Add AWGN noise                    │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  3. Data Formatting                    │
│  ─────────────────                     │
│  • Convert numpy complex to dict       │
│  • Format: {real: float, imag: float}  │
│  • Limit to requested num_samples      │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  4. Send to Frontend                   │
│  ─────────────────                     │
│  • JSON response with signal data      │
│  • Frontend renders constellation      │
│    and time series charts              │
└────────────────────────────────────────┘
```

### Channel Model Details

#### AWGN (Additive White Gaussian Noise)

```python
# Mathematical Model
received_signal = transmitted_signal + noise

# Implementation
signal_power = mean(|signal|²)
SNR_linear = 10^(SNR_dB / 10)
noise_power = signal_power / SNR_linear
noise = sqrt(noise_power/2) · (randn(N) + j·randn(N))
output = signal + noise
```

#### Block Rayleigh Fading

```python
# Mathematical Model — one coefficient per frame
h = (randn() + j·randn()) / √2     ← single scalar
received_signal = h · signal + noise

# Why block fading?
# - Standard for narrowband channels (cognitive radio)
# - Power normalization removes |h| scaling
# - |cumulants| removes arg(h) phase rotation
# - Features become naturally fading-invariant
```

---

## Training Process Flow

This is the most complex phase. Training runs in a **background thread** with progress reporting.

### High-Level Training Flow

```
User Clicks "Train Classifier"
         ↓
┌────────────────────────────────────────┐
│  1. Load Dataset (10%)                 │
│     RML2016.10a cached loading         │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  2. Double-Stratified Sampling (20%)   │
│     Balanced by class AND SNR level    │
│     Low-SNR oversampling               │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  3. Rayleigh Augmentation (35%)        │
│     20% faded copies of training set   │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  4. Feature Extraction (40%)           │
│     43 features per signal             │
│     Power normalization + scaling      │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  5. PSO Feature Selection (50%)        │
│     Binary PSO → feature mask          │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  6. Train RF + SVM (70%)               │
│     80/20 stratified split             │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  7. Evaluate + Ensemble (85%)          │
│     Accuracy-weighted fusion           │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  8. Persist + Plot (100%)              │
│     models.pkl (v2), accuracy_plot.png │
└────────────────────────────────────────┘
```

### Detailed Step 2: Double-Stratified Sampling

```
Input: SNR range [-6, 18], num_samples = 20000
         ↓
┌──────────────────────────────────────────┐
│  Filter dataset to SNR range             │
│  Find unique (modulation, SNR) pairs     │
│  n_bins = 11 mods × 13 SNR levels = 143  │
│  samples_per_bin = 20000 / 143 ≈ 140     │
│                                           │
│  For each (mod, SNR):                    │
│    IF SNR ≤ 0 dB:  sample 2.5× quota    │
│    IF SNR ≤ 5 dB:  sample 1.5× quota    │
│    ELSE:            sample 1× quota      │
│                                           │
│  Cap to 20,000 total if exceeded         │
│  Fill remaining from unselected pool     │
│  Shuffle                                 │
└──────────────────────────────────────────┘
```

**Why low-SNR oversampling?** At low SNR, noise dominates and features collapse. More training samples at low SNR teach the model to handle worst-case conditions without sacrificing high-SNR accuracy.

### Detailed Step 3: Rayleigh Data Augmentation

```
┌──────────────────────────────────────────┐
│  Select 20% of training signals randomly │
│  For each selected signal:               │
│    aug_snr = random(0, 18)               │
│    h = (randn() + j·randn()) / √2       │
│    aug_signal = awgn(h · signal, aug_snr)│
│  Append augmented signals to training set│
│  Append corresponding labels             │
└──────────────────────────────────────────┘
```

**Why only 20%?** Too much fading data dilutes the AWGN patterns. 20% adds just enough fading diversity for Rayleigh robustness while keeping AWGN accuracy intact.

### Detailed Step 4: Feature Extraction

```
For each signal in training set:
         ↓
┌──────────────────────────────────────────┐
│  4a. Power Normalization                  │
│  ──────────────────────                   │
│  signal = signal / √(mean(|signal|²))     │
│  → Unit power, amplitude-invariant        │
└──────────────────────────────────────────┘
         ↓
┌──────────────────────────────────────────┐
│  4b. Compute 11 Moments                  │
│  ──────────────────────                   │
│  m_pq = E[z^(p-q) · conj(z)^q]           │
│  m20, m21, m22, m40, m41, m42, m43        │
│  m60, m61, m62, m63                       │
└──────────────────────────────────────────┘
         ↓
┌──────────────────────────────────────────┐
│  4c. Calculate 9 Cumulants (C₁–C₉)       │
│  ──────────────────────                   │
│  Moment-to-cumulant formulas             │
│  Take |Cₖ| → 9 real values              │
└──────────────────────────────────────────┘
         ↓
┌──────────────────────────────────────────┐
│  4d. Extract 34 Extra Features            │
│  ──────────────────────                   │
│  Amplitude/phase stats (6)               │
│  Instantaneous frequency (4)             │
│  Spectral features (3)                   │
│  Constellation I/Q stats (4)             │
│  Power distribution (2)                  │
│  Autocorrelation (2)                     │
│  Envelope statistics (4)                 │
│  Spectral bandwidth (1)                  │
│  Amplitude CV (1)                        │
│  Phase discontinuity (1)                 │
│  Sideband asymmetry (1)                  │
│  2D constellation density (1)            │
│  PAPR (1)                                │
│  Amplitude clustering (1)               │
│  4th-power phase (1)                     │
│  Amplitude dispersion (1)               │
└──────────────────────────────────────────┘
         ↓
┌──────────────────────────────────────────┐
│  4e. Concatenate → 43-dim vector          │
│  ──────────────────────                   │
│  features = [|C1|,...,|C9|, extras...]    │
└──────────────────────────────────────────┘
         ↓
┌──────────────────────────────────────────┐
│  4f. StandardScaler                       │
│  ──────────────────────                   │
│  Zero mean, unit variance per feature    │
│  Stored for use during inference         │
└──────────────────────────────────────────┘
```

### Detailed Step 5: Binary PSO Feature Selection

```
Initialize: 15 particles (binary vectors of length 43)
         ↓
┌──────────────────────────────────────────────┐
│  For iteration = 1 to 10:                    │
│                                               │
│  ┌──────────────────────────────────────────┐│
│  │ 5a. Evaluate Fitness                     ││
│  │ ──────────────────────                   ││
│  │ For each particle:                       ││
│  │   selected = features[:, mask > 0.5]     ││
│  │   IF selected < 8 → fitness = 0          ││
│  │   ELSE:                                  ││
│  │     rf = RandomForest(n=30)              ││
│  │     fitness = 3-fold stratified CV acc   ││
│  │     fitness -= 0.005 × (n_selected/43)   ││
│  └──────────────────────────────────────────┘│
│         ↓                                     │
│  ┌──────────────────────────────────────────┐│
│  │ 5b. Update Personal & Global Bests       ││
│  │ ──────────────────────                   ││
│  │ IF fitness > pbest_score → update pbest  ││
│  │ IF pbest > gbest → update gbest          ││
│  └──────────────────────────────────────────┘│
│         ↓                                     │
│  ┌──────────────────────────────────────────┐│
│  │ 5c. Velocity & Position Update           ││
│  │ ──────────────────────                   ││
│  │ v = 0.7·v + 1.5·r1·(pbest-pos)          ││
│  │          + 1.5·r2·(gbest-pos)            ││
│  │ v = clip(v, -4, 4)                       ││
│  │ pos = sigmoid(v) > random() → 0 or 1    ││
│  │ Enforce min 8 features                   ││
│  └──────────────────────────────────────────┘│
│                                               │
└──────────────────────────────────────────────┘
         ↓
Output: Boolean mask (43,) — True = selected
```

### Detailed Step 6: Model Training

```
Input: features_selected (PSO-masked), labels y
         ↓
┌──────────────────────────────────────────┐
│  Train/Test Split: 80/20 (stratified)     │
└──────────────────────────────────────────┘
         ↓
┌────────────────────┐  ┌────────────────────┐
│  Random Forest     │  │  SVM (RBF)         │
│  ────────────────  │  │  ────────────────  │
│  n_estimators=500  │  │  kernel="rbf"      │
│  max_depth=30      │  │  C=100             │
│  min_samples_sp=3  │  │  gamma="scale"     │
│  class_weight=bal  │  │  class_weight=bal  │
│  n_jobs=-1         │  │  cap at 18K samps  │
└────────────────────┘  └────────────────────┘
         ↓                        ↓
         └────────┬───────────────┘
                  ↓
┌──────────────────────────────────────────┐
│  Accuracy-Weighted Ensemble              │
│  ──────────────────────                  │
│  w_RF  = acc_RF  / (acc_RF + acc_SVM)    │
│  w_SVM = acc_SVM / (acc_RF + acc_SVM)    │
│  P_ens = w_RF · P_RF + w_SVM · P_SVM    │
│  acc_ens = accuracy(y_test, argmax(P_ens))│
└──────────────────────────────────────────┘
```

---

## Classification Process Flow

```
User Clicks "Classify Signal"
         ↓
┌────────────────────────────────────────┐
│  1. Validate Prerequisites             │
│  ─────────────────                     │
│  • Check signal data exists            │
│  • Check models trained (scaler,       │
│    feature_mask, RF, SVM, encoder)     │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  2. Thread-Safe Model Snapshot         │
│  ─────────────────                     │
│  • Copy scaler, feature_mask, models,  │
│    encoder, ensemble weights           │
│  • Under model_lock                    │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  3. Feature Extraction                 │
│  ─────────────────                     │
│  • Power normalize signal              │
│  • Extract 43 features                 │
│  • Scale with stored StandardScaler    │
│  • Apply PSO feature mask              │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  4. Individual Model Predictions       │
│  ─────────────────                     │
│  RF:  predict_proba → label, conf      │
│  SVM: predict_proba → label, conf      │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  5. Decision Logic                     │
│  ─────────────────                     │
│  IF RF == SVM AND max(conf) > 0.65:    │
│    → "agreement" (both models agree)   │
│    → final = agreed prediction         │
│    → confidence = max(conf_RF, conf_SVM)│
│  ELSE:                                 │
│    → "fusion" (weighted ensemble)      │
│    → P_ens = w_RF·P_RF + w_SVM·P_SVM  │
│    → final = argmax(P_ens)             │
│    → confidence = max(P_ens)           │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  6. Confidence Status                  │
│  ─────────────────                     │
│  IF confidence ≥ 0.65: "CONFIDENT"     │
│  ELSE: "LOW_CONFIDENCE"                │
│    → Show top-2 alternative            │
└────────────────────────────────────────┘
         ↓
┌────────────────────────────────────────┐
│  7. Return Results                     │
│  ─────────────────                     │
│  {                                     │
│    final_prediction, final_confidence, │
│    confidence_status, vote_method,     │
│    top_2: [{pred, conf}, ...],         │
│    results: {RF, SVM, ENSEMBLE},       │
│    model_accuracy: {RF, SVM, ENSEMBLE} │
│  }                                     │
└────────────────────────────────────────┘
```

---

## Analysis Endpoints Flow

### SNR vs Accuracy

```
User Clicks "SNR vs Accuracy"
         ↓
┌────────────────────────────────────────┐
│  1. Load dataset, filter to SNR range  │
│  2. Stratified sampling by (mod, SNR)  │
│  3. For each unique SNR level:         │
│     • Extract features, scale, mask    │
│     • RF predict, SVM predict          │
│     • Ensemble = w_RF·P_RF + w_SVM·P_SVM│
│     • Compute accuracy for each        │
│  4. Return {snr: [...],               │
│             RF: [...],                 │
│             SVM: [...],                │
│             ENSEMBLE: [...]}           │
└────────────────────────────────────────┘
         ↓
Frontend renders multi-line chart
(RF green, SVM purple, Ensemble orange)
```

### Confusion Matrix

```
User Clicks "Confusion Matrix"
         ↓
┌────────────────────────────────────────┐
│  1. Use stored X_test and y_test       │
│  2. Compute ensemble predictions       │
│     P_ens = w_RF·P_RF + w_SVM·P_SVM   │
│  3. Build confusion matrix             │
│  4. Return {confusion_matrix: [[...]],  │
│             classes: [...]}             │
└────────────────────────────────────────┘
         ↓
Frontend renders heatmap table
(11×11 grid with intensity coloring)
```

---

## Algorithm Details

### Algorithm Complexity Analysis

#### Time Complexity

| Operation | Complexity | Typical Time |
|---|---|---|
| Dataset loading | O(N) | 2–5s (first load) |
| Stratified sampling | O(N) | 0.1s |
| Feature extraction (per signal) | O(L) | 0.5ms |
| Feature extraction (20K signals) | O(K·L) | 10s |
| PSO iteration (per particle) | O(K·F) | 2s |
| PSO total (15 particles × 10 iter) | O(P·I·K·F) | 5 min |
| RF training (500 trees) | O(K·F·T) | 30s |
| SVM training (RBF) | O(K²·F) | 2 min |
| Single classification | O(F·T) | 5ms |

Where:
- N = total dataset size (~220K signals)
- K = training samples (20,000)
- L = signal length (128)
- F = features (43, reduced by PSO)
- T = RF trees (500)
- P = PSO particles (15)
- I = PSO iterations (10)

#### Space Complexity

| Data Structure | Space | Typical Size |
|---|---|---|
| RML2016.10a dataset | O(N·L) | ~640 MB |
| Feature matrix (20K×43) | O(K·F) | ~6.5 MB |
| RF model (500 trees) | — | ~200 MB |
| SVM model | — | ~100 MB |
| Feature mask | O(F) | 43 bytes |
| Scaler parameters | O(F) | 688 bytes |

---

## Decision Tree: What Happens When?

```
User Action: Get Sample
  ├─→ Modulation types loaded?
  │   ├─→ NO: Show connection error
  │   └─→ YES: Fetch from dataset
  └─→ Display constellation + time series

User Action: Train Classifier
  ├─→ Already training?
  │   ├─→ YES: Return "already in progress"
  │   └─→ NO: Spawn background thread
  ├─→ Frontend starts polling /training_status
  └─→ On completion: load accuracy plot

User Action: Classify Signal
  ├─→ Signal data available?
  │   ├─→ NO: Show error "Generate signal first"
  │   └─→ YES: Continue ↓
  ├─→ Model trained? (scaler + mask + models)
  │   ├─→ NO: Show error "Model not trained"
  │   └─→ YES: Continue ↓
  ├─→ RF and SVM agree?
  │   ├─→ YES + confident: Use agreement
  │   └─→ NO: Use ensemble fusion
  └─→ Display results with confidence status

User Action: SNR vs Accuracy
  ├─→ Model trained?
  │   ├─→ NO: Show error
  │   └─→ YES: Compute per-SNR accuracy
  └─→ Display multi-line chart

User Action: Confusion Matrix
  ├─→ Test data stored?
  │   ├─→ NO: Show error "retrain model"
  │   └─→ YES: Compute confusion matrix
  └─→ Display heatmap
```

---

## Error Handling Flow

```
Every API Call
  ↓
Try:
  Execute operation
  ↓
  Success? → Return result
  ↓
Catch Exception:
  ↓
  Is it HTTPException (400/404/422/500)?
    YES → Return error detail as JSON
  ↓
  Is it a training error?
    YES → Set training_status.error
         → Frontend shows error in progress panel
  ↓
  Unknown error?
    YES → traceback.print_exc()
         → Return 500 with message
```

---

## Summary

The AMR system follows a clear workflow:

1. **Sampling**: Fetch real signals from RML2016.10a dataset, apply channel effects
2. **Training**: Double-stratified sampling → Rayleigh augmentation → 43-feature extraction → PSO selection → RF + SVM training → accuracy-weighted ensemble
3. **Classification**: Feature extraction → RF + SVM prediction → agreement check → ensemble fusion → confidence-aware output
4. **Analysis**: Per-SNR evaluation, confusion matrix, and accuracy visualization

The key innovations are:
- **43 multi-domain features** covering cumulants, spectral, constellation, and statistical domains
- **Binary PSO** for interpretable, wrapper-based feature selection
- **Accuracy-weighted ensemble** with confidence-aware decision logic
- **Block Rayleigh fading** with power normalization for fading invariance
- **Thread-safe** background training with progress reporting

---

**See also:**
- [VISUALIZATION_GUIDE.md](./VISUALIZATION_GUIDE.md) — Chart explanations
- [CODE_EXPLANATION.md](./CODE_EXPLANATION.md) — Detailed code walkthrough
