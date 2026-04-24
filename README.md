# Automatic Modulation Recognition (AMR) System

An AI-powered signal classification system that automatically identifies digital modulation schemes from raw I/Q signal data using higher-order cumulants, multi-domain feature extraction, Binary PSO feature selection, and an RF+SVM ensemble classifier.

## 🎯 Project Overview

This system implements an advanced modulation recognition framework using the **RadioML 2016.10a** real-world dataset. It extracts **43 multi-domain features** from complex baseband signals, applies **Binary Particle Swarm Optimization (PSO)** to select the most discriminative feature subset, and classifies signals using a **Random Forest + SVM accuracy-weighted ensemble**.

### Supported Modulation Types

All 11 modulation types present in the RML2016.10a dataset are supported (loaded dynamically):

- **PSK Family**: BPSK, QPSK, 8PSK
- **QAM Family**: QAM16, QAM64
- **PAM Family**: PAM4
- **Analog**: AM-DSB, AM-SSB, WBFM
- **FSK Family**: CPFSK, GFSK

## 🏗️ Architecture

### Backend (FastAPI + Python)

- **Dataset**: RML2016.10a real-world RadioML dataset (pickle format)
- **Feature Extraction**: 43 multi-domain features — 9 higher-order cumulants (C₁–C₉), amplitude/phase statistics, instantaneous frequency, spectral features, constellation density, power distribution, autocorrelation, PAPR, and targeted confusion resolvers
- **Feature Selection**: Binary PSO — wrapper-based selection maximizing 3-fold stratified cross-validation accuracy
- **Classifiers**: Random Forest (500 trees) + SVM (RBF kernel, C=100) + Accuracy-Weighted Ensemble fusion
- **Channel Models**: AWGN and block Rayleigh fading
- **Training**: Background thread with progress reporting, double-stratified sampling, Rayleigh data augmentation (20%)
- **Inference**: Confidence-aware decision logic with agreement check and top-2 predictions
- **Thread Safety**: Separate locks for dataset, training state, and model access

### Frontend (Next.js + React + TypeScript)

- **Single-Page Dashboard**: Signal generation, training, and classification in a unified layout
- **Signal Visualizations**: Constellation diagram and I/Q time series
- **Training Monitor**: Real-time progress bar with stage reporting
- **Classification Panel**: Final prediction with confidence status (CONFIDENT / LOW_CONFIDENCE), individual RF/SVM/Ensemble results, and top-2 alternatives
- **Analysis Tools**: SNR vs Accuracy multi-line chart, Confusion Matrix heatmap, Accuracy comparison bar chart, and backend-generated accuracy plot

## 📋 Prerequisites

### Backend Requirements

```
python >= 3.8
fastapi
uvicorn
numpy
scikit-learn
matplotlib
pydantic
```

### Frontend Requirements

```
node >= 18.0.0
next >= 16.0.0
react >= 19.0.0
typescript >= 5.0.0
recharts
lucide-react
tailwindcss >= 4.0
```

## 🚀 Installation

### 1. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Ensure RML2016.10a_dict.pkl is in the backend/ directory

# Run the server
python main.py
```

The API will be available at `http://localhost:8000`

### 2. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Run development server
npm run dev
```

The application will be available at `http://localhost:3000`

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/modulation_types` | List all modulation types from dataset |
| `POST` | `/get_sample` | Get a signal sample from dataset with channel effects |
| `POST` | `/train_classifier` | Start background training (RF + SVM + Ensemble) |
| `GET` | `/training_status` | Poll training progress (stage, percentage, message) |
| `POST` | `/classify` | Classify a signal using trained models |
| `POST` | `/snr_accuracy` | Compute per-SNR accuracy for RF, SVM, and Ensemble |
| `GET` | `/confusion_matrix` | Get ensemble confusion matrix from test data |
| `GET` | `/get_accuracy_plot` | Get backend-generated accuracy comparison plot |

### Example: Get Sample

```http
POST /get_sample
Content-Type: application/json

{
  "modulation_type": "QPSK",
  "num_samples": 128,
  "snr_db": 10.0,
  "channel_type": "AWGN"
}
```

### Example: Train Classifier

```http
POST /train_classifier
Content-Type: application/json

{
  "num_samples": 20000,
  "snr_range": [-6, 18],
  "channel_type": "AWGN"
}
```

### Example: Classify Signal

```http
POST /classify
Content-Type: application/json

{
  "signal_data": [{"real": 0.5, "imag": -0.3}, ...],
  "channel_type": "AWGN"
}
```

**Response includes:**
- `final_prediction`, `final_confidence`, `confidence_status`
- `vote_method` — how the final decision was made (agreement vs fusion)
- `top_2` — top 2 predictions with confidences
- `results` — individual RF, SVM, and Ensemble predictions
- `model_accuracy` — stored training accuracy for each model

## 🔬 Technical Details

### 43 Multi-Domain Feature Vector

| Group | Features | Count |
|-------|----------|-------|
| Higher-Order Cumulants | \|C₁\|, \|C₂\|, …, \|C₉\| (2nd, 4th, 6th order) | 9 |
| Amplitude / Phase | mean, std, max, min of amplitude; mean, std of phase | 6 |
| Instantaneous Frequency | mean, std, max, min of dφ/dt | 4 |
| Spectral | coefficient of variation, peak ratio, concentration ratio | 3 |
| Constellation | std and mean of real/imag axes | 4 |
| Power Distribution | 25th and 75th percentile of power | 2 |
| Autocorrelation | \|R_xx(1)\|, \|R_xx(2)\| | 2 |
| Envelope Statistics | normalized 4th moment, amplitude entropy, per-axis kurtosis (I, Q) | 4 |
| Spectral Bandwidth | 90% energy bandwidth fraction | 1 |
| Amplitude CV | std/mean of envelope | 1 |
| Phase Discontinuity | fraction of phase jumps > π/4 | 1 |
| Sideband Asymmetry | |left − right| / total spectrum | 1 |
| 2D Constellation Density | occupied bins in IQ histogram | 1 |
| PAPR | peak-to-average power ratio | 1 |
| Amplitude Clustering | significant amplitude bins count | 1 |
| 4th-Power Phase | PSK order detector (x⁴ concentration) | 1 |
| Amplitude Dispersion | Var(\|x\|) / E[\|x\|] | 1 |
| **Total** | | **43** |

### Binary PSO Feature Selection

- **Objective**: Maximize 3-fold stratified cross-validation accuracy (RF-based fitness)
- **Representation**: Binary vector — 1 = include feature, 0 = exclude
- **Parameters**: 15 particles, 10 iterations, minimum 8 features
- **Parsimony penalty**: Slight bias toward smaller subsets (0.5% per feature ratio)

### Ensemble Decision Logic

1. **Agreement check**: If RF and SVM predict the same class AND max confidence > 65% → use that prediction
2. **Ensemble fallback**: Otherwise, use accuracy-weighted probability fusion (w_RF × P_RF + w_SVM × P_SVM)
3. **Confidence status**: CONFIDENT if final confidence ≥ 65%, otherwise LOW_CONFIDENCE with top-2 alternative shown

### Channel Models

- **AWGN**: Standard additive white Gaussian noise
- **Block Rayleigh**: Single complex fading coefficient per frame (narrowband model). Power normalization before feature extraction removes amplitude scaling; |cumulants| removes phase rotation.

## 🎮 Usage Guide

### 1. Train the Classifier

1. Set number of training samples (default: 20,000)
2. Set SNR range (default: -6 to 18 dB)
3. Click "Train Classifier"
4. Monitor progress through loading, sampling, augmentation, feature extraction, PSO selection, model training, and evaluation stages
5. View accuracy results when complete

### 2. Generate & Visualize a Signal

1. Select modulation type from dropdown (populated from dataset)
2. Adjust SNR level (-20 to +20 dB)
3. Choose noise type (AWGN or Rayleigh)
4. Click "Get Sample"
5. View constellation diagram and time series

### 3. Classify a Signal

1. Ensure a signal sample is loaded
2. Click "Classify Signal"
3. View final prediction with confidence status
4. Check individual RF, SVM, and Ensemble results
5. If LOW_CONFIDENCE, review the alternative prediction

### 4. Analyze Performance

- **SNR vs Accuracy**: See how RF, SVM, and Ensemble perform across SNR levels
- **Confusion Matrix**: Identify which modulation types are commonly confused
- **Accuracy Plot**: View the backend-generated comparison chart

## 📝 Research Citation

```bibtex
@article{hussain2022automatic,
  title={Automatic Modulation Recognition Based on the Optimized Linear Combination of Higher-Order Cumulants},
  author={Hussain, Asad and Alam, Sheraz and Ghauri, Sajjad A and Ali, Mubashir and Sherazi, Husnain Raza and Akhunzada, Adnan and Bibi, Iram and Gani, Abdullah},
  journal={Sensors},
  volume={22},
  number={19},
  pages={7488},
  year={2022},
  publisher={MDPI}
}
```

## 📄 License

This project is based on open-access research published under CC BY 4.0 license.

---

**Built with ❤️ using FastAPI, React, Next.js, scikit-learn, and Binary PSO**
