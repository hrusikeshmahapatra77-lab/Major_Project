import pickle, numpy as np
from sklearn.metrics import accuracy_score

# Load trained model
with open("models.pkl", "rb") as f:
    data = pickle.load(f)

# v2 format: (models, encoder, feature_mask, scaler, X_test, y_test, acc, ens_w, "v2")
if len(data) == 9 and data[-1] == "v2":
    models, le, feat_mask, scaler, X_test, y_test, acc, ens_w = data[:8]
    print("=== MODEL FORMAT: v2 (PSO Feature Selection) ===\n")
    print("=== STORED TRAINING ACCURACY ===")
    for k, v in acc.items():
        print(f"  {k}: {v*100:.1f}%")
    print(f"\nEnsemble weights: RF={ens_w['rf']:.3f}, SVM={ens_w['svm']:.3f}")
    print(f"Test set size: {len(y_test)}")
    print(f"Classes: {le.classes_.tolist()}")
    print(f"\nPSO Feature Mask: {np.sum(feat_mask)}/{len(feat_mask)} features selected")
    print(f"Selected indices: {np.where(feat_mask)[0].tolist()}")

    # Re-evaluate on stored test data
    prob_rf = models["rf"].predict_proba(X_test)
    prob_svm = models["svm"].predict_proba(X_test)

    acc_rf = accuracy_score(y_test, np.argmax(prob_rf, axis=1))
    acc_svm = accuracy_score(y_test, np.argmax(prob_svm, axis=1))

    # Accuracy-weighted ensemble
    prob_ens = ens_w["rf"] * prob_rf + ens_w["svm"] * prob_svm
    acc_ens = accuracy_score(y_test, np.argmax(prob_ens, axis=1))

    print(f"\n=== RE-EVALUATED ON TEST SET ===")
    print(f"  RF:       {acc_rf*100:.1f}%")
    print(f"  SVM:      {acc_svm*100:.1f}%")
    print(f"  ENSEMBLE: {acc_ens*100:.1f}%")

    # Per-class accuracy (RF)
    print(f"\n=== PER-CLASS ACCURACY (RF) ===")
    for cls_idx in range(len(le.classes_)):
        mask = y_test == cls_idx
        if mask.sum() > 0:
            pred = np.argmax(prob_rf[mask], axis=1)
            cls_acc = accuracy_score(y_test[mask], pred)
            print(f"  {le.classes_[cls_idx]:8s}: {cls_acc*100:.1f}% ({mask.sum()} samples)")

    # Per-class accuracy (SVM)
    print(f"\n=== PER-CLASS ACCURACY (SVM) ===")
    for cls_idx in range(len(le.classes_)):
        mask = y_test == cls_idx
        if mask.sum() > 0:
            pred = np.argmax(prob_svm[mask], axis=1)
            cls_acc = accuracy_score(y_test[mask], pred)
            print(f"  {le.classes_[cls_idx]:8s}: {cls_acc*100:.1f}% ({mask.sum()} samples)")

    # Per-class accuracy (Ensemble)
    print(f"\n=== PER-CLASS ACCURACY (ENSEMBLE) ===")
    for cls_idx in range(len(le.classes_)):
        mask = y_test == cls_idx
        if mask.sum() > 0:
            pred = np.argmax(prob_ens[mask], axis=1)
            cls_acc = accuracy_score(y_test[mask], pred)
            print(f"  {le.classes_[cls_idx]:8s}: {cls_acc*100:.1f}% ({mask.sum()} samples)")

elif len(data) == 8:
    print("=== OLD MODEL FORMAT (GA+PSO weights) ===")
    print("Please retrain with the new PSO Feature Selection pipeline.")
else:
    print(f"Unknown model format with {len(data)} fields")
