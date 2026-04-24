# 📊 Visualization Guide

This document explains all the charts and visualizations in the AMR System UI, their purpose, and how to interpret them.

---

## Table of Contents

1. [Overview](#overview)
2. [Constellation Diagram](#constellation-diagram)
3. [Signal Time Series](#signal-time-series)
4. [Classification Results Panel](#classification-results-panel)
5. [Model Accuracy Comparison](#model-accuracy-comparison)
6. [SNR vs Accuracy Chart](#snr-vs-accuracy-chart)
7. [Confusion Matrix Heatmap](#confusion-matrix-heatmap)
8. [Backend Accuracy Plot](#backend-accuracy-plot)
9. [Info Cards](#info-cards)
10. [Reading the Charts Together](#reading-the-charts-together)

---

## Overview

The AMR system provides visualizations across three stages:

```
┌─────────────────────────────────────────────┐
│  After Signal Sampling:                     │
│  • Constellation Diagram                    │
│  • Signal Time Series (I/Q)                 │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│  After Classification:                      │
│  • Final Prediction with Confidence Status  │
│  • Individual Model Results (RF/SVM/ENS)    │
│  • Model Accuracy Comparison Bar Chart      │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│  Analysis (on demand):                      │
│  • SNR vs Accuracy Multi-Line Chart         │
│  • Confusion Matrix Heatmap                 │
│  • Backend Accuracy Plot (matplotlib)       │
└─────────────────────────────────────────────┘
```

---

## Constellation Diagram

### What Is It?

A **2D scatter plot** showing the complex signal in the I-Q plane:

- **X-axis (I)**: In-Phase component (real part)
- **Y-axis (Q)**: Quadrature component (imaginary part)
- **Each dot**: One signal sample from the RML2016.10a dataset

### Why Is It Important?

The constellation diagram is **the visual signature** of a modulation scheme. Each modulation type produces a unique geometric pattern of points in the complex plane.

### What You Should See (11 Modulation Types)

#### PSK Family

**BPSK**: 2 points on the I-axis (±1)
```
    Q
    ↑
    |
●───┼───●   Two clusters on real axis
    |
────┼────→ I
```

**QPSK**: 4 points at 45° angles
```
    Q
    ↑
 ●  |  ●    Four clusters at corners
────┼────→ I
 ●  |  ●
```

**8PSK**: 8 points equally spaced on a circle
```
    Q
    ↑
  ● ● ●     Eight points on unit circle
 ●  |  ●    (45° spacing)
  ● ● ●
────┼────→ I
```

#### QAM Family

**QAM16**: 4×4 grid (16 points)
```
    Q
    ↑
 ●●●●       16 points in grid
 ●●●●
────┼────→ I
 ●●●●
 ●●●●
```

**QAM64**: 8×8 grid (64 points)
```
    Q
    ↑
 ●●●●●●●●   64 points, dense grid
 ●●●●●●●●   (8 rows × 8 columns)
 ●●●●●●●●
 ●●●●●●●●
────┼────→ I
 ●●●●●●●●
 ●●●●●●●●
 ●●●●●●●●
 ●●●●●●●●
```

#### Analog Modulations

**AM-DSB / AM-SSB / WBFM**: Continuous amplitude distributions, not discrete points. Appear as clouds or lines rather than grids.

#### FSK Family

**CPFSK / GFSK**: Constant envelope (points on a circle) with varying phase.

### Effect of Noise

| SNR Level | Constellation Appearance |
|---|---|
| **High (≥ 15 dB)** | Clear, distinct clusters; grid patterns visible |
| **Moderate (5–10 dB)** | Clusters spread but still identifiable |
| **Low (0–5 dB)** | Clusters overlap; pattern barely visible |
| **Very Low (< 0 dB)** | Random scatter; noise dominates signal |

### Effect of Rayleigh Fading

Block Rayleigh fading rotates and scales the entire constellation by a single complex coefficient h. The pattern shape is preserved but rotated/scaled randomly.

---

## Signal Time Series

### What Is It?

A **line chart** showing how the signal's I/Q components vary over sample index:

- **X-axis**: Sample index (0 to N-1)
- **Y-axis**: Amplitude
- **Cyan line**: Real (I) component
- **Purple line**: Imaginary (Q) component

### What to Look For

| Modulation | Real (I) Component | Imaginary (Q) Component |
|---|---|---|
| **BPSK** | Jumps between ±1 | Near zero |
| **QPSK** | Jumps between ±0.707 | Jumps between ±0.707 |
| **QAM16** | 4 amplitude levels | 4 amplitude levels |
| **QAM64** | 8 amplitude levels | 8 amplitude levels |
| **AM-DSB** | Smooth amplitude variations | Near zero |
| **WBFM** | Constant amplitude, varying phase | Constant amplitude |
| **CPFSK** | Continuous phase transitions | Continuous phase transitions |

### Noise Effects

- **Clean signal**: Sharp transitions, clear amplitude levels
- **Noisy signal**: Jagged lines, amplitude levels blurred
- **Heavily noisy**: Random-looking waveform

---

## Classification Results Panel

### What Is It?

The right column of the dashboard showing the classification output after clicking "Classify Signal".

### Components

#### 1. Final Prediction Box

The top box shows the system's final decision:

```
┌────────────────────────────────────────┐
│  FINAL PREDICTION          ✓ Confident │
│                                        │
│  QPSK                          92.4%   │
│  ████████████████████████████░░░░░░░   │
│                                        │
│  agreement (RF & SVM agree)            │
└────────────────────────────────────────┘
```

**Elements:**
- **Prediction name**: The identified modulation type
- **Confidence percentage**: How confident the system is (0–100%)
- **Confidence bar**: Visual representation of confidence
- **Confidence status badge**:
  - **✓ Confident** (green): confidence ≥ 65%
  - **⚠ Low Confidence** (amber): confidence < 65%
- **Vote method**: How the decision was made:
  - `agreement (RF & SVM agree)` — both models predicted the same class with high confidence
  - `fusion (RF=52%, SVM=48%)` — models disagreed, used accuracy-weighted ensemble

#### 2. Low-Confidence Alternative

When confidence is LOW, a secondary prediction is shown:

```
┌────────────────────────────────────────┐
│  ⚠ Low Confidence                      │
│  AM-DSB                        43.2%   │
│  ─────────────────────────────────     │
│  Alternative: AM-SSB (38.1%)           │
└────────────────────────────────────────┘
```

This helps identify ambiguous cases where two modulation types look similar (e.g., QAM16 vs QAM64 at low SNR).

#### 3. Individual Model Results

Below the final prediction, three cards show each model's output:

```
RF:       QPSK  (89.2%)
SVM:      QPSK  (94.1%)
ENSEMBLE: QPSK  (91.8%)
```

Each card has:
- Model name (RF / SVM / ENSEMBLE) color-coded
- Predicted modulation
- Confidence with progress bar

### Interpreting Agreement vs Fusion

| Scenario | vote_method | Meaning |
|---|---|---|
| RF=QPSK, SVM=QPSK, max conf > 65% | `agreement` | Strong prediction — both models agree |
| RF=QPSK, SVM=8PSK | `fusion (RF=52%, SVM=48%)` | Models disagree — ensemble resolves |
| RF=QAM16, SVM=QAM16, max conf < 65% | `fusion` | Models agree but low confidence |

---

## Model Accuracy Comparison

### What Is It?

A **bar chart** showing the training accuracy of each model, displayed after classification:

- **X-axis**: Model names (RF, SVM, ENSEMBLE)
- **Y-axis**: Accuracy (0–100%)
- **Colors**: Green (RF), Purple (SVM), Orange (Ensemble)

### What You Should See

```
Accuracy (%)
   ↑
100|
 90|    ████      ████      ████
 80|    ████      ████      ████
 70|    ████      ████      ████
   └────RF────────SVM───────ENS──→
```

**Ideal pattern:**
- Ensemble ≥ max(RF, SVM) — the ensemble should always match or beat individual models
- RF and SVM should be competitive (within ~5% of each other)

**Warning signs:**
- Ensemble lower than RF or SVM → something wrong with fusion weights
- One model much weaker → that model may be underfitting

---

## SNR vs Accuracy Chart

### What Is It?

A **multi-line chart** showing how classification accuracy varies with SNR level:

- **X-axis**: SNR (dB) — from lowest to highest in the evaluated range
- **Y-axis**: Accuracy (0–100%)
- **Green line**: Random Forest
- **Purple line**: SVM
- **Orange line**: Ensemble

### How to Read It

#### Typical Pattern

```
Accuracy (%)
   ↑
100|                          ●──●──●  ← High SNR: near-perfect
 90|                    ●──●
 80|              ●──●
 70|        ●──●
 60|  ●──●
 50|●
   └──-6──-2──2──6──10──14──18──→ SNR (dB)
```

**Expected behavior:**
- Accuracy increases monotonically with SNR
- At low SNR (< 0 dB): accuracy drops significantly (noise dominates)
- At high SNR (> 10 dB): accuracy plateaus near the maximum
- Ensemble line should be at or above both individual models at every SNR

#### What Different Patterns Mean

| Pattern | Meaning |
|---|---|
| Smooth S-curve | Normal — performance scales with signal quality |
| Flat at high SNR (< 95%) | Feature confusion between similar modulations (e.g., QAM16/QAM64) |
| Sudden drop at low SNR | Expected — features collapse under noise |
| Ensemble below RF or SVM | Ensemble weights suboptimal — may need retraining |
| All lines converge at high SNR | Good — all models saturate at peak accuracy |

### Practical Use

1. **Identify operational range**: Find the SNR where accuracy exceeds your threshold (e.g., 80%)
2. **Compare models**: See which model is strongest at different SNR levels
3. **Validate ensemble**: Confirm ensemble consistently outperforms or matches individual models
4. **Detect weaknesses**: Flat regions indicate feature limitations for certain modulation pairs

---

## Confusion Matrix Heatmap

### What Is It?

An **11×11 grid** showing how often each modulation type is correctly classified vs misclassified:

- **Rows**: True (actual) modulation labels
- **Columns**: Predicted modulation labels
- **Cell color**: Darker = more samples classified that way
- **Cell value**: Count of samples

### How to Read It

```
True ↓ / Pred →   BPSK  QPSK  8PSK  QAM16  QAM64  ...
BPSK              [150]   0     0     0      0
QPSK                0   [148]   2     0      0
8PSK                0     3   [145]   2      0
QAM16               0     0     1   [140]   9
QAM64               0     0     0     8   [142]
...
```

**Reading:**
- **Diagonal cells** (bold brackets): Correct classifications — higher is better
- **Off-diagonal cells**: Misclassifications — lower is better
- **Row reading**: "Of all true QPSK signals, 148 were correctly identified, 2 were confused with 8PSK"
- **Column reading**: "Of all signals predicted as QAM16, 1 was actually 8PSK, 8 were QAM64"

### Common Confusion Patterns

| Confused Pair | Why |
|---|---|
| QAM16 ↔ QAM64 | Similar constellation structure; differ in density |
| QPSK ↔ 8PSK | Both PSK; differ in number of phase points |
| AM-DSB ↔ AM-SSB | Similar amplitude modulation; differ in spectrum |
| CPFSK ↔ GFSK | Both FSK; differ in pulse shaping |

### Ideal vs Problematic Matrix

**Ideal**: Bright diagonal, dark off-diagonal (all samples on diagonal)

**Problematic**: Bright clusters off the diagonal indicate systematic confusion between specific modulation pairs.

### Practical Use

1. **Identify confused pairs**: Bright off-diagonal cells reveal which modulations the system struggles to separate
2. **Guide feature engineering**: Confusion between specific pairs suggests adding targeted features
3. **Evaluate fairness**: Check if some modulations have much lower accuracy than others
4. **Paper results**: The confusion matrix is essential for research publications

---

## Backend Accuracy Plot

### What Is It?

A **matplotlib-generated PNG image** served from the backend, showing a bar chart of RF vs SVM vs Ensemble accuracy.

### How It's Generated

After training completes, the backend calls `plot_accuracy()` which:
1. Creates a matplotlib figure with three colored bars
2. Labels each bar with the accuracy value
3. Saves to `accuracy_plot.png`
4. Frontend fetches it via `GET /get_accuracy_plot`

### When to Use

- After training to quickly verify model performance
- For screenshots in reports or presentations
- When you want a publication-quality chart (matplotlib renders are higher quality than browser charts)

---

## Info Cards

### What Are They?

Three cards at the bottom of the dashboard summarizing the system's key technical features:

#### Card 1: 43 Multi-Domain Features (Cyan)
```
⚡ 43 Multi-Domain Features
Cumulants, amplitude/phase stats, instantaneous
frequency, spectral features, constellation density,
power distribution, and cyclic autocorrelation —
PSO auto-selects the best subset.
```

#### Card 2: PSO Feature Selection (Green)
```
🧠 PSO Feature Selection
Binary Particle Swarm Optimization selects the
most discriminative feature subset by maximizing
cross-validation accuracy.
```

#### Card 3: Decision Fusion System (Violet)
```
📈 Decision Fusion System
Random Forest + SVM with dynamic confidence-weighted
fusion (temperature-softmax). Agreement check for
high-confidence output, ensemble fallback when
models disagree.
```

---

## Reading the Charts Together

### Complete Analysis Workflow

#### Step 1: Train the Classifier

```
Look at:
  1. Training progress panel → All stages complete?
  2. Accuracy plot → RF vs SVM vs Ensemble performance

Questions:
  ✓ Did training complete without errors?
  ✓ Is ensemble accuracy ≥ max(RF, SVM)?
  ✓ Are all accuracies above 60%?
```

#### Step 2: Generate & Visualize Signal

```
Look at:
  1. Constellation Diagram → Does pattern match modulation type?
  2. Time Series → Is noise level acceptable?

Questions:
  ✓ Can you see the constellation pattern?
  ✓ Are amplitude levels distinguishable?
  ✓ Does the pattern change with SNR slider?
```

#### Step 3: Classify Signal

```
Look at:
  1. Final Prediction → Correct modulation?
  2. Confidence Status → CONFIDENT or LOW_CONFIDENCE?
  3. Vote Method → Agreement or fusion?
  4. Individual Models → Do RF and SVM agree?
  5. Model Accuracy Bar Chart → Overall performance

Questions:
  ✓ Is confidence high (> 65%)?
  ✓ Do all three models predict the same type?
  ✓ Does prediction match the signal you generated?
```

#### Step 4: Analyze Performance

```
Look at:
  1. SNR vs Accuracy → Performance across SNR levels
  2. Confusion Matrix → Which pairs are confused?

Questions:
  ✓ At what SNR does accuracy exceed 80%?
  ✓ Which modulation pairs are most confused?
  ✓ Does ensemble outperform individual models?
```

### Example: Successful Classification Flow

**1. Train** → RF: 85.2%, SVM: 83.8%, Ensemble: 87.1% ✓

**2. Get Sample** → QPSK at 10 dB AWGN
- Constellation: 4 clear clusters at 45° angles ✓
- Time series: Both I and Q oscillate between ±0.7 ✓

**3. Classify** →
- Final: QPSK (92.4%) ✓ CONFIDENT
- RF: QPSK (89.2%), SVM: QPSK (94.1%), Ensemble: QPSK (91.8%)
- Vote: "agreement (RF & SVM agree)" ✓

**4. Analyze** →
- SNR chart: All lines rise from ~50% at -6 dB to ~95% at 18 dB ✓
- Confusion matrix: Diagonal dominant, slight QAM16↔QAM64 confusion ✓

### Example: Troubleshooting Failed Classification

**Problem**: System predicts QAM16 but generated QPSK at 0 dB

**Investigation:**
1. **Constellation**: Clusters very spread, overlapping → SNR too low
2. **Confidence**: LOW_CONFIDENCE (43%) → system is uncertain
3. **Individual models**: RF=QAM16, SVM=QPSK → disagreement
4. **Vote method**: "fusion" → ensemble had to resolve disagreement
5. **Top-2**: QAM16 (43%), QPSK (38%) → very close

**Root cause**: At 0 dB SNR, QPSK constellation noise spread looks similar to QAM16 constellation.

**Solution**: Increase SNR to 5+ dB for reliable classification, or retrain with more low-SNR samples.

---

## Visual Debugging Guide

### Problem: Constellation Looks Random

**Symptoms**: No visible pattern, random scatter

**Causes & Solutions**:
1. SNR too low → Increase to 10+ dB
2. Rayleigh fading → Try AWGN first for clearer pattern
3. Backend not running → Check connection error banner

### Problem: Classification Always Wrong

**Symptoms**: Predictions don't match generated signal

**Causes & Solutions**:
1. Model not trained → Train the classifier first
2. Models loaded from old format → Retrain (v2 format required)
3. Very low SNR → Increase SNR, features collapse under noise

### Problem: Training Stuck or Failed

**Symptoms**: Progress bar stops or error appears

**Causes & Solutions**:
1. Dataset not found → Ensure `RML2016.10a_dict.pkl` is in `backend/`
2. Memory error → Reduce training samples (try 10,000)
3. Already training → Wait for current training to complete

### Problem: SNR Accuracy Flat at Low Values

**Symptoms**: All models show ~10–20% accuracy even at high SNR

**Causes & Solutions**:
1. Model not properly trained → Check if training completed successfully
2. Old model format → Delete `models.pkl` and retrain

---

## Summary

### Chart Purpose Quick Reference

| Chart | Primary Purpose | When Available |
|---|---|---|
| **Constellation Diagram** | Verify modulation pattern visually | After Get Sample |
| **Time Series** | Check signal quality and noise level | After Get Sample |
| **Classification Results** | View predictions with confidence | After Classify |
| **Model Accuracy Bar** | Compare RF vs SVM vs Ensemble accuracy | After Classify |
| **SNR vs Accuracy** | Performance across noise levels | On demand (button) |
| **Confusion Matrix** | Identify confused modulation pairs | On demand (button) |
| **Accuracy Plot** | Backend-rendered accuracy comparison | On demand (button) |

---

**See also:**
- [CODE_EXPLANATION.md](./CODE_EXPLANATION.md) — Detailed code walkthrough
- [PROCESS_FLOW.md](./PROCESS_FLOW.md) — Algorithm workflow
