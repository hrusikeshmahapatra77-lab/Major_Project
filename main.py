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

# ─── Globals ──────────────────────────────────────────────────────────────────
X_test_global    = None
y_test_global    = None
models           = {}
label_encoder    = None
accuracy_results = {}
ensemble_w       = {"rf": 0.5, "svm": 0.5}   # accuracy-weighted fusion coefficients
feature_mask     = None                        # boolean array — PSO-selected features
scaler           = None
cached_signals   = None
cached_labels    = None

dataset_lock  = threading.Lock()
training_lock = threading.Lock()
model_lock    = threading.Lock()

DATASET_PATH = os.getenv("DATASET_PATH", "RML2016.10a_dict.pkl")


# ─── Dataset Loader ───────────────────────────────────────────────────────────

class DatasetLoader:
    @staticmethod
    def load_radioml(path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found at {path}")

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


def get_dataset():
    global cached_signals, cached_labels
    with dataset_lock:
        if cached_signals is None:
            cached_signals, cached_labels = DatasetLoader.load_radioml(DATASET_PATH)
    return cached_signals, cached_labels


# ─── Helper: extract typed arrays from label list ────────────────────────────

def extract_mods_snrs(labels):
    mods = np.array([m for m, s in labels], dtype=object)
    snrs = np.array([int(s) for m, s in labels], dtype=np.int32)
    return mods, snrs


# ─── Persist / Load models ────────────────────────────────────────────────────

def load_models():
    global models, label_encoder, feature_mask, scaler
    global X_test_global, y_test_global, ensemble_w

    if not os.path.exists("models.pkl"):
        models, feature_mask, scaler, label_encoder = {}, None, None, None
        return

    with open("models.pkl", "rb") as f:
        data = pickle.load(f)

    # Version 2 format (PSO feature selection):
    # (models, encoder, feature_mask, scaler, X_test, y_test, acc, ens_w, "v2")
    if len(data) == 9 and data[-1] == "v2":
        models, label_encoder, feature_mask, scaler, \
            X_test_global, y_test_global, acc, ensemble_w = data[:8]
        accuracy_results.update(acc)
    else:
        # Legacy format (GA+PSO weights) — must retrain
        print("WARNING: Old model format detected (GA+PSO weights). Please retrain.")
        models          = {}
        feature_mask    = None
        scaler          = None
        label_encoder   = None


load_models()

training_status = {
    "is_training":  False,
    "stage":        "idle",
    "progress_pct": 0,
    "message":      "No training run yet.",
    "error":        None,
}


# ─── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(title="AMR System API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response models ────────────────────────────────────────────────

class SignalRequest(BaseModel):
    modulation_type: str
    num_samples:     int   = 1024
    snr_db:          float = 5.0
    channel_type:    str   = "AWGN"


class ComplexNumber(BaseModel):
    real: float
    imag: float


class ClassificationRequest(BaseModel):
    signal_data:  List[ComplexNumber]
    channel_type: str = "AWGN"


class TrainingRequest(BaseModel):
    num_samples: int         = 20000
    # Include moderate negative SNR for paper results; avoid extreme noise (-8/-10)
    snr_range:   List[float] = [-6, 18]
    channel_type: str        = "AWGN"


# ─── Channel Models ───────────────────────────────────────────────────────────

class Channel:
    @staticmethod
    def add_awgn(signal: np.ndarray, snr_db: float) -> np.ndarray:
        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear   = 10 ** (snr_db / 10)
        noise_power  = signal_power / snr_linear
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )
        return signal + noise

    @staticmethod
    def rayleigh_fading(signal: np.ndarray, snr_db: float) -> np.ndarray:
        """Block Rayleigh fading: single complex coefficient per frame.

        This is the standard model for narrowband channels (cognitive radio,
        military comms).  With power normalisation before feature extraction
        the amplitude scaling is removed; taking |cumulants| removes the
        phase rotation — so features become naturally fading-invariant.
        """
        h = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
        return Channel.add_awgn(h * signal, snr_db)


# ─── Feature helpers ──────────────────────────────────────────────────────────

def _amp_entropy(amp: np.ndarray, bins: int = 30) -> float:
    """Shannon entropy of the amplitude histogram.
    QAM64 has more distinct amplitude levels → higher entropy than QAM16."""
    hist, _ = np.histogram(amp, bins=bins, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log(hist + 1e-10)))


def _kurtosis(x: np.ndarray) -> float:
    """Excess kurtosis — different for 4-level (QAM16) vs 8-level (QAM64) per axis."""
    m = np.mean(x)
    s = np.std(x) + 1e-10
    return float(np.mean(((x - m) / s) ** 4) - 3.0)


def _spectral_bandwidth_90(spectrum: np.ndarray) -> float:
    """Fraction of frequency bins holding 90% of total spectral energy.
    WBFM → wide (high), AM-DSB → narrow (low)."""
    energy = spectrum ** 2
    sorted_energy = np.sort(energy)[::-1]
    cumulative = np.cumsum(sorted_energy) / (np.sum(sorted_energy) + 1e-10)
    k90 = int(np.searchsorted(cumulative, 0.9)) + 1
    return float(k90 / len(spectrum))


def _constellation_density_2d(signal: np.ndarray, bins: int = 20) -> float:
    """Count occupied bins in a 2D IQ histogram.
    QAM64 fills more bins (denser constellation) than QAM16."""
    iq = signal / (np.max(np.abs(signal)) + 1e-10)
    hist, _, _ = np.histogram2d(np.real(iq), np.imag(iq), bins=bins)
    return float(np.sum(hist > 0))


# ─── Higher-Order Cumulant Extraction ────────────────────────────────────────

class CumulantExtractor:
    @staticmethod
    def compute_moment(signal: np.ndarray, p: int, q: int) -> complex:
        return np.mean(signal ** (p - q) * np.conj(signal) ** q)

    @staticmethod
    def extract_hocs(signal: np.ndarray) -> np.ndarray:
        cm = CumulantExtractor.compute_moment
        m20 = cm(signal, 2, 0)
        m21 = cm(signal, 2, 1)
        m22 = cm(signal, 2, 2)
        m40 = cm(signal, 4, 0)
        m41 = cm(signal, 4, 1)
        m42 = cm(signal, 4, 2)
        m43 = cm(signal, 4, 3)
        m60 = cm(signal, 6, 0)
        m61 = cm(signal, 6, 1)
        m62 = cm(signal, 6, 2)
        m63 = cm(signal, 6, 3)

        c1  = m20
        c2  = m21
        c3  = m40 - 3 * (m20 ** 2)
        c4  = m41 - 3 * m21 * m20
        c5  = m42 - np.abs(m20) ** 2 - 2 * (m21 ** 2)
        c6  = m60 - 15 * m40 * m20 + 30 * (m20 ** 3)
        c7  = m61 - 5 * m21 * m40 - 10 * m20 * m41 + 30 * (m20 ** 2) * m21
        c8  = (m62 - 6 * m20 * m42 - 8 * m21 * m41 - m22 * m40
               + 6 * (m20 ** 2) * m22 + 24 * (m21 ** 2) * m20)
        c9  = (m63 - 9 * m42 * m21 - 3 * m20 * m43 - 3 * m22 * m41
               + 12 * (m21 ** 3) + 18 * m20 * m22 * m21)

        # ── Amplitude / Phase statistics (6 features) ────────────────────
        amp   = np.abs(signal)
        phase = np.angle(signal)

        # ── Instantaneous frequency statistics (4 features) ──────────────
        inst_phase = np.unwrap(np.angle(signal))
        inst_freq  = np.diff(inst_phase)

        # ── Spectral features (3 features) ───────────────────────────────
        spectrum   = np.abs(np.fft.fft(signal))
        spec_mean  = np.mean(spectrum) + 1e-10

        # ── Constellation features (4 features) ──────────────────────────
        sig_real = np.real(signal)
        sig_imag = np.imag(signal)

        # ── Power distribution (2 features) ─────────────────────────────
        power = np.abs(signal) ** 2

        cumulants = np.array([
            np.abs(c1), np.abs(c2), np.abs(c3), np.abs(c4), np.abs(c5),
            np.abs(c6), np.abs(c7), np.abs(c8), np.abs(c9)
        ])
        extras = np.array([
            # Amplitude/Phase (6)
            np.mean(amp), np.std(amp),
            np.mean(phase), np.std(phase),
            np.max(amp), np.min(amp),
            # Instantaneous frequency (4) — separates FSK family
            np.mean(inst_freq), np.std(inst_freq),
            np.max(inst_freq), np.min(inst_freq),
            # Spectral (3) — separates QAM orders and AM vs FM
            np.std(spectrum) / spec_mean,                                   # spectral coefficient of variation (σ/μ of |X(k)|)
            float(np.max(spectrum) / spec_mean),                            # spectral peak ratio
            float(np.sum(spectrum**4) / (np.sum(spectrum**2)**2 + 1e-10)),  # spectral concentration ratio (Σ|X|⁴/(Σ|X|²)²)
            # Constellation (4) — separates QAM16 vs QAM64
            np.std(sig_real), np.std(sig_imag),
            np.mean(sig_real), np.mean(sig_imag),
            # Power distribution (2)
            float(np.percentile(power, 25)),
            float(np.percentile(power, 75)),
            # Autocorrelation magnitude (2) — captures periodicity in FSK/FM
            float(np.abs(np.mean(signal * np.conj(np.roll(signal, 1))))),  # |R_xx(1)|
            float(np.abs(np.mean(signal * np.conj(np.roll(signal, 2))))),  # |R_xx(2)|
            # Normalized fourth moment of envelope (1) — E[|x|⁴]/E[|x|²]²
            float(np.mean(np.abs(signal)**4) / (np.mean(np.abs(signal)**2)**2 + 1e-10)),
            # Amplitude histogram entropy (1) — QAM64 has more levels → higher entropy
            float(_amp_entropy(amp)),
            # Per-axis kurtosis (2) — QAM16 has 4 levels/axis, QAM64 has 8
            float(_kurtosis(sig_real)),
            float(_kurtosis(sig_imag)),
            # Spectral bandwidth (1) — fraction of spectrum holding 90% energy
            float(_spectral_bandwidth_90(spectrum)),
            # Amplitude coefficient of variation (1) — std/mean of envelope
            float(np.std(amp) / (np.mean(amp) + 1e-10)),
            # Phase discontinuity rate (1) — fraction of sharp phase jumps
            float(np.mean(np.abs(np.diff(phase)) > (np.pi / 4))),
            # Sideband asymmetry (1) — |left - right| / (left + right)
            float(abs(np.sum(spectrum[:len(spectrum)//2]) - np.sum(spectrum[len(spectrum)//2:]))
                  / (np.sum(spectrum) + 1e-10)),
            # 2D constellation density (1) — occupied IQ bins
            float(_constellation_density_2d(signal)),
            # PAPR (1) — peak-to-average power ratio
            float(np.max(power) / (np.mean(power) + 1e-10)),
            # Amplitude level clustering (1) — number of significant amplitude bins
            float((lambda h: np.sum(h > np.max(h) * 0.1))(np.histogram(amp, bins=10)[0])),
            # ── Targeted confusion resolvers ──────────────────────────────
            # 4th-power phase concentration (1) — PSK order detector
            # QPSK ≈ 1.0 (4 phases collapse under x⁴), 8PSK ≈ 0
            float(np.abs(np.mean((signal / (np.abs(signal) + 1e-10)) ** 4))),
            # Amplitude index of dispersion (1) — Var(|x|)/E[|x|], QAM64 > QAM16
            float(np.var(np.abs(signal)) / (np.mean(np.abs(signal)) + 1e-10)),
        ])
        return np.concatenate([cumulants, extras])


# ─── Binary PSO Feature Selection ────────────────────────────────────────────

class BinaryPSOFeatureSelector:
    """Binary PSO for wrapper-based feature selection.

    Each particle is a binary vector: 1 = include feature, 0 = exclude.
    Fitness = 3-fold stratified cross-validation accuracy of a fast RF
    classifier, with a slight parsimony penalty to encourage smaller subsets.

    This produces an interpretable, sparse feature subset that directly
    maximises classification performance — cleaner and more effective than
    continuous feature weighting (GA+PSO).
    """

    def __init__(self, n_particles=10, iterations=10, min_features=8):
        self.n_particles  = n_particles
        self.iterations   = iterations
        self.min_features = min_features

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

    def fitness(self, mask, features, labels):
        """Evaluate feature subset via 3-fold stratified cross-validation."""
        selected = np.where(mask > 0.5)[0]
        if len(selected) < self.min_features:
            return 0.0
        X_sel = features[:, selected]
        rf = RandomForestClassifier(n_estimators=30, random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        score = cross_val_score(rf, X_sel, labels, cv=cv, scoring="accuracy").mean()
        # Slight parsimony penalty — prefer fewer features when accuracy is similar
        penalty = 0.005 * len(selected) / features.shape[1]
        return score - penalty

    def optimize(self, features, labels):
        """Run Binary PSO to find the optimal feature subset.

        Returns
        -------
        mask : np.ndarray of bool, shape (n_features,)
            True for selected features, False for excluded.
        """
        n_feat = features.shape[1]

        # Initialise velocities and positions
        vel = np.random.randn(self.n_particles, n_feat) * 0.5
        pos = (self._sigmoid(vel) > np.random.rand(self.n_particles, n_feat)).astype(float)

        # Ensure every particle has at least min_features selected
        for i in range(self.n_particles):
            while np.sum(pos[i] > 0.5) < self.min_features:
                pos[i, np.random.randint(n_feat)] = 1.0

        # Evaluate initial population
        pbest = pos.copy()
        pbest_scores = np.array([
            self.fitness(p, features, labels) for p in pos
        ])
        gbest       = pbest[np.argmax(pbest_scores)].copy()
        gbest_score = float(np.max(pbest_scores))

        w, c1, c2 = 0.7, 1.5, 1.5

        for it in range(self.iterations):
            for i in range(self.n_particles):
                r1 = np.random.rand(n_feat)
                r2 = np.random.rand(n_feat)
                vel[i] = (w * vel[i]
                          + c1 * r1 * (pbest[i] - pos[i])
                          + c2 * r2 * (gbest    - pos[i]))
                vel[i] = np.clip(vel[i], -4, 4)          # velocity clamping

                # Binary update via sigmoid transfer function
                prob = self._sigmoid(vel[i])
                pos[i] = (prob > np.random.rand(n_feat)).astype(float)

                # Enforce minimum features
                while np.sum(pos[i] > 0.5) < self.min_features:
                    pos[i, np.random.randint(n_feat)] = 1.0

                score = self.fitness(pos[i], features, labels)
                if score > pbest_scores[i]:
                    pbest[i]        = pos[i].copy()
                    pbest_scores[i] = score

            best_idx = np.argmax(pbest_scores)
            if pbest_scores[best_idx] > gbest_score:
                gbest       = pbest[best_idx].copy()
                gbest_score = pbest_scores[best_idx]

            print(f"  PSO iteration {it+1}/{self.iterations}: "
                  f"best CV accuracy = {gbest_score:.4f}, "
                  f"features = {int(np.sum(gbest > 0.5))}/{n_feat}")

        mask = gbest > 0.5
        print(f"\n  PSO selected {np.sum(mask)}/{n_feat} features "
              f"(best CV accuracy: {gbest_score:.4f})")
        return mask


# ─── Plotting ─────────────────────────────────────────────────────────────────

def plot_accuracy(results: dict) -> str:
    methods    = list(results.keys())
    accuracies = list(results.values())

    plt.figure(figsize=(9, 5))
    colors = ["#4C9BE8", "#E8A04C", "#27AE60"]
    bars = plt.bar(methods, accuracies, color=colors[:len(methods)])
    for bar, v in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.xlabel("Method")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.1)
    plt.title("RF vs SVM vs Ensemble Accuracy (PSO-Selected Features)")
    plt.tight_layout()
    path = "accuracy_plot.png"
    plt.savefig(path)
    plt.close()
    return path


# ─── Training (background thread) ────────────────────────────────────────────

def run_training(request: TrainingRequest):
    global models, label_encoder, scaler, feature_mask, accuracy_results
    global X_test_global, y_test_global, ensemble_w

    def set_status(stage, pct, msg="", err=None):
        with training_lock:
            training_status.update(
                stage=stage, progress_pct=pct, message=msg,
                error=err, is_training=(err is None and pct < 100)
            )

    try:
        set_status("loading", 10)
        signals, labels = get_dataset()

        set_status("sampling", 20)

        if len(request.snr_range) != 2 or request.snr_range[0] > request.snr_range[1]:
            raise ValueError("snr_range must be [min, max]")

        mods_all, snrs_all = extract_mods_snrs(labels)

        snr_lo = int(request.snr_range[0])
        snr_hi = int(request.snr_range[1])
        valid_mask_arr = (snrs_all >= snr_lo) & (snrs_all <= snr_hi)

        signals_filt = signals[valid_mask_arr]
        mods_filt    = mods_all[valid_mask_arr]
        snrs_filt    = snrs_all[valid_mask_arr]

        if len(signals_filt) == 0:
            raise ValueError("No samples found in the requested SNR range")

        # Double-stratified sampling: balanced by BOTH class AND SNR level.
        # This ensures the model learns each modulation's pattern at every SNR,
        # preventing high-SNR confusion caused by under-representation.
        num_samples      = min(request.num_samples, len(signals_filt))
        unique_mods      = np.unique(mods_filt)
        unique_snrs      = np.unique(snrs_filt)
        n_bins           = len(unique_mods) * len(unique_snrs)
        samples_per_bin  = max(1, num_samples // n_bins)
        selected         = []

        for mod in unique_mods:
            for snr_val in unique_snrs:
                idx = np.where((mods_filt == mod) & (snrs_filt == snr_val))[0]
                if len(idx) == 0:
                    continue
                # Oversample low-SNR bins for robustness
                spb = samples_per_bin
                if snr_val <= 0:
                    spb = int(samples_per_bin * 2.5)
                elif snr_val <= 5:
                    spb = int(samples_per_bin * 1.5)
                chosen = np.random.choice(idx, min(spb, len(idx)), replace=len(idx) < spb)
                selected.extend(chosen)

        selected = np.array(selected)

        # Cap to requested budget — biased sampling can exceed num_samples
        if len(selected) > num_samples:
            np.random.shuffle(selected)
            selected = selected[:num_samples]

        # Fill remaining quota from unselected pool
        if len(selected) < num_samples:
            extra_pool = np.setdiff1d(np.arange(len(signals_filt)), selected)
            if len(extra_pool):
                extra = np.random.choice(
                    extra_pool,
                    min(num_samples - len(selected), len(extra_pool)),
                    replace=False,
                )
                selected = np.concatenate([selected, extra])

        np.random.shuffle(selected)
        signals_sub = signals_filt[selected]
        mods_sub    = mods_filt[selected]

        # ── Light data augmentation: Rayleigh fading copies (15%) ─────────
        # A small fraction of faded copies teaches the model that block
        # Rayleigh fading doesn't change fundamental modulation features
        # (power-normalisation removes amplitude scaling, |cumulants|
        # removes phase rotation).  15% keeps AWGN accuracy intact while
        # adding just enough fading diversity for Rayleigh robustness.
        set_status("data augmentation", 35)
        n_aug   = max(1, len(signals_sub) * 20 // 100)   # 20% of training set
        aug_idx = np.random.choice(len(signals_sub), n_aug, replace=False)
        aug_sigs = []
        for i in aug_idx:
            sig = signals_sub[i]
            aug_snr = np.random.uniform(0, 18)
            aug_sigs.append(Channel.rayleigh_fading(sig, aug_snr))
        signals_sub = np.concatenate([signals_sub, np.array(aug_sigs)], axis=0)
        mods_sub    = np.concatenate([mods_sub,    mods_sub[aug_idx]],  axis=0)

        # ── Feature extraction ───────────────────────────────────────────────
        set_status("feature extraction", 40)
        extractor = CumulantExtractor()
        features  = np.array([
            extractor.extract_hocs(sig / (np.sqrt(np.mean(np.abs(sig)**2)) + 1e-8))
            for sig in signals_sub
        ])

        # ── Scaling ──────────────────────────────────────────────────────────
        new_scaler = StandardScaler()
        features   = new_scaler.fit_transform(features)

        # ── Label encoding ───────────────────────────────────────────────────
        # Fit on ALL mods from the full dataset so every class is always known
        new_encoder = LabelEncoder()
        _, full_labels = get_dataset()
        new_encoder.fit([str(m) for m, _ in full_labels])
        y = new_encoder.transform(mods_sub.astype(str))

        # ── PSO Feature Selection ────────────────────────────────────────────
        # Binary PSO selects the most discriminative feature subset by directly
        # maximising 3-fold stratified CV accuracy.  This replaces the previous
        # GA+PSO continuous weighting, which used Fisher's criterion as a proxy
        # and actually reduced accuracy (71.1% → 70.9%).
        set_status("PSO feature selection", 50, "Running Binary PSO feature selection...")
        selector = BinaryPSOFeatureSelector(
            n_particles=15, iterations=10, min_features=8
        )
        new_feature_mask = selector.optimize(features, y)
        features_selected = features[:, new_feature_mask]

        # ── Train / test split ───────────────────────────────────────────────
        set_status("training models", 70)
        idx_all = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            idx_all, test_size=0.2, random_state=42, stratify=y
        )

        X_train = features_selected[train_idx]
        X_test  = features_selected[test_idx]
        y_train = y[train_idx]
        y_test  = y[test_idx]

        # ── Train classifiers ────────────────────────────────────────────────
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=30, min_samples_split=3,
            min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf.fit(X_train, y_train)

        svm = SVC(probability=True, kernel="rbf", C=100, gamma="scale",
                  class_weight="balanced")
        # SVM with RBF kernel is O(n²) — cap training set for speed
        if len(X_train) > 18000:
            svm_idx = np.random.choice(len(X_train), 18000, replace=False)
            svm.fit(X_train[svm_idx], y_train[svm_idx])
        else:
            svm.fit(X_train, y_train)

        # ── Evaluate ─────────────────────────────────────────────────────────
        set_status("evaluating", 85)

        acc_rf  = accuracy_score(y_test, rf.predict(X_test))
        acc_svm = accuracy_score(y_test, svm.predict(X_test))

        # Accuracy-weighted ensemble: w = acc / (acc_rf + acc_svm)
        # Simple, clean, mathematically sound — gives more weight to the
        # more accurate classifier, weights sum to 1.
        w_rf  = acc_rf  / (acc_rf + acc_svm)
        w_svm = acc_svm / (acc_rf + acc_svm)

        prob_rf  = rf.predict_proba(X_test)
        prob_svm = svm.predict_proba(X_test)

        if prob_rf.shape != prob_svm.shape:
            raise ValueError("Model class shape mismatch between RF and SVM")

        prob_ens   = w_rf * prob_rf + w_svm * prob_svm
        y_pred_ens = np.argmax(prob_ens, axis=1)
        acc_ens    = accuracy_score(y_test, y_pred_ens)

        results = {
            "RF":       float(acc_rf),
            "SVM":      float(acc_svm),
            "ENSEMBLE": float(acc_ens),
        }
        new_ens_w = {"rf": float(w_rf), "svm": float(w_svm)}

        new_models = {"rf": rf, "svm": svm}

        # ── Commit to globals (under model_lock) ──────────────────────────────
        with model_lock:
            models        = new_models
            label_encoder = new_encoder
            feature_mask  = new_feature_mask
            scaler        = new_scaler
            X_test_global = X_test
            y_test_global = y_test
            ensemble_w    = new_ens_w

        with training_lock:
            accuracy_results.clear()
            accuracy_results.update(results)

        # ── Persist (v2 format) ───────────────────────────────────────────────
        with open("models.tmp.pkl", "wb") as f:
            pickle.dump(
                (new_models, new_encoder, new_feature_mask, new_scaler,
                 X_test, y_test, results, new_ens_w, "v2"),
                f,
            )
        os.replace("models.tmp.pkl", "models.pkl")

        plot_accuracy(results)
        set_status("completed", 100, "Training completed successfully")

    except Exception as exc:
        import traceback
        traceback.print_exc()
        with training_lock:
            training_status.update(
                is_training=False,
                stage="error",
                error=str(exc),
                message=f"Training failed: {exc}",
            )


# ─── API endpoints ────────────────────────────────────────────────────────────

@app.get("/")
def read_root():
    return {"message": "AMR System API", "status": "active"}


@app.post("/train_classifier")
def train_classifier(request: TrainingRequest):
    with training_lock:
        if training_status["is_training"]:
            return {"message": "Training already in progress"}

    thread = threading.Thread(target=run_training, args=(request,), daemon=True)
    thread.start()
    return {"message": "Training started in background"}


@app.get("/training_status")
def get_training_status():
    with training_lock:
        return dict(training_status)


@app.post("/get_sample")
def get_sample(request: SignalRequest):
    signals, labels = get_dataset()
    mods_all, snrs_all = extract_mods_snrs(labels)

    max_snr = int(np.max(snrs_all))
    indices = np.where(
        (mods_all == request.modulation_type) & (snrs_all == max_snr)
    )[0]

    if len(indices) == 0:
        raise HTTPException(status_code=404, detail="Modulation type not found in dataset")

    signal = signals[np.random.choice(indices)].copy()

    if request.channel_type == "AWGN":
        signal = Channel.add_awgn(signal, request.snr_db)
    else:
        signal = Channel.rayleigh_fading(signal, request.snr_db)

    n = min(request.num_samples, len(signal))
    return {
        "modulation":   request.modulation_type,
        "snr_db":       request.snr_db,
        "channel_type": request.channel_type,
        "signal_data":  [{"real": float(s.real), "imag": float(s.imag)} for s in signal[:n]],
    }


@app.post("/classify")
def classify_signal(request: ClassificationRequest):
    # ── Thread-safe snapshot of model state ──────────────────────────────────
    with model_lock:
        cur_scaler       = scaler
        cur_feature_mask = feature_mask.copy() if feature_mask is not None else None
        cur_models       = models
        cur_encoder      = label_encoder
        cur_ens_w        = dict(ensemble_w)

    # ── Guards ───────────────────────────────────────────────────────────────
    if cur_scaler is None or cur_feature_mask is None:
        raise HTTPException(status_code=400, detail="Model not initialized — train first")
    if not cur_models:
        raise HTTPException(status_code=400, detail="Model not trained")
    if cur_encoder is None:
        raise HTTPException(status_code=400, detail="Label encoder not initialized")
    if "rf" not in cur_models or "svm" not in cur_models:
        raise HTTPException(status_code=400, detail="Model artifacts incomplete — retrain")

    # ── Signal validation ─────────────────────────────────────────────────────
    signal = np.array([complex(s.real, s.imag) for s in request.signal_data])

    if len(signal) < 32:
        raise HTTPException(status_code=422, detail="Signal too short (minimum 32 samples)")
    if np.any(np.isnan(signal)) or np.any(np.isinf(signal)):
        raise HTTPException(status_code=422, detail="Signal contains NaN or Inf values")

    # ── Feature extraction (same preprocessing as training) ────────────────────
    signal = signal / (np.sqrt(np.mean(np.abs(signal)**2)) + 1e-8)
    feats  = CumulantExtractor.extract_hocs(signal).reshape(1, -1)
    feats  = cur_scaler.transform(feats)
    feats_selected = feats[:, cur_feature_mask]            # PSO-selected features

    # ── RF prediction ─────────────────────────────────────────────────────────
    rf_model  = cur_models["rf"]
    prob_rf   = rf_model.predict_proba(feats_selected)
    pred_rf   = np.argmax(prob_rf, axis=1)[0]
    conf_rf   = float(np.max(prob_rf))
    label_rf  = str(cur_encoder.inverse_transform([pred_rf])[0])

    # ── SVM prediction ────────────────────────────────────────────────────────
    svm_m     = cur_models["svm"]
    prob_svm  = svm_m.predict_proba(feats_selected)
    pred_svm  = np.argmax(prob_svm, axis=1)[0]
    conf_svm  = float(np.max(prob_svm))
    label_svm = str(cur_encoder.inverse_transform([pred_svm])[0])

    # ── Accuracy-Weighted Ensemble (for reporting) ────────────────────────────
    if prob_rf.shape != prob_svm.shape:
        raise HTTPException(status_code=500, detail="Model class count mismatch")

    prob_ens   = cur_ens_w["rf"] * prob_rf + cur_ens_w["svm"] * prob_svm
    pred_ens   = np.argmax(prob_ens, axis=1)[0]
    conf_ens   = float(np.max(prob_ens))
    label_ens  = str(cur_encoder.inverse_transform([pred_ens])[0])

    # ── Confidence Consistency Check ──────────────────────────────────────────
    if label_rf == label_svm and max(conf_rf, conf_svm) > 0.65:
        # Strong agreement — both models agree AND at least one is confident
        final_prediction = label_rf
        final_confidence = max(conf_rf, conf_svm)
        vote_method = "agreement (RF & SVM agree)"
    else:
        # Fallback to accuracy-weighted ensemble fusion
        final_prediction = label_ens
        final_confidence = conf_ens
        vote_method = f"fusion (RF={cur_ens_w['rf']:.0%}, SVM={cur_ens_w['svm']:.0%})"

    # ── Confidence-aware status ───────────────────────────────────────────────
    CONFIDENCE_THRESHOLD = 0.65
    confidence_status = "CONFIDENT" if final_confidence >= CONFIDENCE_THRESHOLD else "LOW_CONFIDENCE"

    # ── Top-2 predictions from ensemble probabilities ─────────────────────────
    top2_idx    = np.argsort(prob_ens[0])[-2:][::-1]
    top2_labels = cur_encoder.inverse_transform(top2_idx).tolist()
    top2_confs  = prob_ens[0][top2_idx].tolist()

    with training_lock:
        cur_accuracy = dict(accuracy_results)

    return {
        "final_prediction":  final_prediction,
        "final_confidence":  final_confidence,
        "confidence_status": confidence_status,
        "vote_method":       vote_method,
        "top_2": [
            {"prediction": str(top2_labels[0]), "confidence": float(top2_confs[0])},
            {"prediction": str(top2_labels[1]), "confidence": float(top2_confs[1])},
        ],
        "results": {
            "RF":       {"prediction": label_rf,  "confidence": conf_rf},
            "SVM":      {"prediction": label_svm, "confidence": conf_svm},
            "ENSEMBLE": {"prediction": label_ens, "confidence": conf_ens},
        },
        "model_accuracy": cur_accuracy,
    }


@app.post("/snr_accuracy")
def snr_accuracy(request: TrainingRequest):
    # ── Thread-safe snapshot ──────────────────────────────────────────────────
    with model_lock:
        cur_scaler       = scaler
        cur_feature_mask = feature_mask.copy() if feature_mask is not None else None
        cur_models       = models
        cur_encoder      = label_encoder
        cur_ens_w        = dict(ensemble_w)

    if cur_scaler is None or cur_feature_mask is None:
        raise HTTPException(status_code=400, detail="Model not fully initialized")
    if cur_encoder is None:
        raise HTTPException(status_code=400, detail="Label encoder not initialized")
    if "rf" not in cur_models or "svm" not in cur_models:
        raise HTTPException(status_code=400, detail="Models not properly initialized")

    if len(request.snr_range) != 2 or request.snr_range[0] > request.snr_range[1]:
        raise HTTPException(status_code=422, detail="snr_range must be [min, max]")

    # ── Load data and apply consistent typed extraction ───────────────────────
    signals, labels = get_dataset()
    mods_all, snrs_all = extract_mods_snrs(labels)

    snr_lo = np.int32(request.snr_range[0])
    snr_hi = np.int32(request.snr_range[1])
    valid_mask_arr = (snrs_all >= snr_lo) & (snrs_all <= snr_hi)

    signals_filt = signals[valid_mask_arr]
    mods_filt    = mods_all[valid_mask_arr]
    snrs_filt    = snrs_all[valid_mask_arr]

    if len(signals_filt) == 0:
        raise HTTPException(status_code=400, detail="No samples in the requested SNR range")

    # ── Stratified sampling by (mod, snr) pair ────────────────────────────────
    num_samples  = min(request.num_samples, len(signals_filt))
    unique_pairs = list(set(zip(mods_filt.tolist(), snrs_filt.tolist())))
    spp          = max(1, num_samples // len(unique_pairs))
    selected     = []

    for mod, snr_val in unique_pairs:
        idx = np.where((mods_filt == mod) & (snrs_filt == np.int32(snr_val)))[0]
        if len(idx) == 0:
            continue
        chosen = np.random.choice(idx, min(spp, len(idx)), replace=False)
        selected.extend(chosen.tolist())

    selected = np.array(selected, dtype=np.int64)

    # Fill remaining quota
    if len(selected) < num_samples:
        extra_pool = np.setdiff1d(np.arange(len(signals_filt)), selected)
        if len(extra_pool):
            extra = np.random.choice(
                extra_pool,
                min(num_samples - len(selected), len(extra_pool)),
                replace=False,
            )
            selected = np.concatenate([selected, extra])

    np.random.shuffle(selected)
    signals_sub = signals_filt[selected]
    mods_sub    = mods_filt[selected]
    snrs_sub    = snrs_filt[selected].astype(np.int32)

    # ── Unique SNR levels to iterate ─────────────────────────────────────────
    snr_values = sorted(int(s) for s in np.unique(snrs_sub))

    extractor = CumulantExtractor()
    acc_rf, acc_svm, acc_ens = [], [], []

    # ── Per-SNR evaluation loop ───────────────────────────────────────────────
    for snr in snr_values:
        mask_snr    = (snrs_sub == np.int32(snr))
        sigs_snr    = signals_sub[mask_snr]
        labels_snr  = mods_sub[mask_snr]

        if len(sigs_snr) == 0:
            acc_rf.append(0.0)
            acc_svm.append(0.0)
            acc_ens.append(0.0)
            continue

        feats = np.array([
            extractor.extract_hocs(sig / (np.sqrt(np.mean(np.abs(sig)**2)) + 1e-8))
            for sig in sigs_snr
        ])
        feats = cur_scaler.transform(feats)
        feats_selected = feats[:, cur_feature_mask]      # PSO-selected features

        unknown = set(labels_snr.tolist()) - set(cur_encoder.classes_.tolist())
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unknown modulations: {unknown}")

        y_snr = cur_encoder.transform(labels_snr.astype(str))

        prob_rf  = cur_models["rf"].predict_proba(feats_selected)
        prob_svm = cur_models["svm"].predict_proba(feats_selected)

        if prob_rf.shape != prob_svm.shape:
            raise HTTPException(status_code=500, detail="Model class count mismatch")

        # Accuracy-weighted ensemble
        prob_ens_arr = cur_ens_w["rf"] * prob_rf + cur_ens_w["svm"] * prob_svm
        y_pred_rf    = np.argmax(prob_rf, axis=1)
        y_pred_svm   = np.argmax(prob_svm, axis=1)
        y_pred_ens   = np.argmax(prob_ens_arr, axis=1)

        acc_rf.append(float(accuracy_score(y_snr, y_pred_rf)))
        acc_svm.append(float(accuracy_score(y_snr, y_pred_svm)))
        acc_ens.append(float(accuracy_score(y_snr, y_pred_ens)))

    return {"snr": snr_values, "RF": acc_rf, "SVM": acc_svm, "ENSEMBLE": acc_ens}


@app.get("/confusion_matrix")
def get_confusion_matrix():
    with model_lock:
        cur_models  = models
        cur_encoder = label_encoder
        cur_X_test  = X_test_global
        cur_y_test  = y_test_global
        cur_ens_w   = dict(ensemble_w)

    if not cur_models:
        raise HTTPException(status_code=400, detail="Model not trained")
    if cur_encoder is None:
        raise HTTPException(status_code=400, detail="Label encoder not initialized")
    if cur_X_test is None or cur_y_test is None:
        raise HTTPException(status_code=400, detail="No test data stored — retrain the model")
    if "rf" not in cur_models or "svm" not in cur_models:
        raise HTTPException(status_code=400, detail="Models not properly initialized")

    # Accuracy-weighted ensemble
    prob_rf  = cur_models["rf"].predict_proba(cur_X_test)
    prob_svm = cur_models["svm"].predict_proba(cur_X_test)

    prob_ens = cur_ens_w["rf"] * prob_rf + cur_ens_w["svm"] * prob_svm
    y_pred   = np.argmax(prob_ens, axis=1)
    cm       = confusion_matrix(cur_y_test, y_pred)

    return {
        "confusion_matrix": cm.tolist(),
        "classes":          cur_encoder.classes_.tolist(),
    }


@app.get("/get_accuracy_plot")
def get_accuracy_plot():
    path = "accuracy_plot.png"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Plot not found — train the model first")
    return FileResponse(path, media_type="image/png")


@app.get("/modulation_types")
def get_modulation_types():
    _, labels = get_dataset()
    unique_mods = sorted(set(str(m) for m, _ in labels))
    return {"types": unique_mods}


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
