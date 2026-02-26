"""
fitzpatrick_classifier/evaluation/evaluator.py
------------------------------------------------
Comprehensive evaluation for lesion-robust Fitzpatrick skin tone classifier.

Outputs:
  1. Overall accuracy, macro-F1, per-class F1 (FST I–VI)
  2. Confusion matrix (normalised + raw)
  3. Per-disease-partition fairness analysis:
       - Accuracy stratified by disease category (three_partition_label)
       - Equitable Opportunity gap across FST classes
  4. Ablation comparison support (no-mask vs. LAB vs. YCbCr)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report
)

logger = logging.getLogger(__name__)

FITZPATRICK_LABELS = ["FST I", "FST II", "FST III", "FST IV", "FST V", "FST VI"]


# ─────────────────────────────────────────────
# Core inference
# ─────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> pd.DataFrame:
    """
    Run full inference and return a results DataFrame.

    Returns
    -------
    df : columns = [md5hash, true_label, pred_label, pred_prob_0..5,
                    disease_label, three_partition, confidence]
    """
    model.eval()
    model.to(device)

    records = []

    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].cpu().numpy()
        metas = batch["meta"]

        with autocast(enabled=use_amp and device.type == "cuda"):
            logits, _ = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()

        preds = probs.argmax(axis=1)
        confidences = probs.max(axis=1)

        B = len(labels)
        for i in range(B):
            record = {
                "md5hash": metas["md5hash"][i],
                "true_label": int(labels[i]),
                "pred_label": int(preds[i]),
                "confidence": float(confidences[i]),
                "disease_label": metas["disease_label"][i],
                "three_partition": metas["three_partition"][i],
            }
            for c in range(6):
                record[f"prob_fst{c+1}"] = float(probs[i, c])
            records.append(record)

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# Metrics computation
# ─────────────────────────────────────────────

def compute_overall_metrics(results_df: pd.DataFrame) -> Dict:
    """Compute overall classification metrics."""
    y_true = results_df["true_label"].values
    y_pred = results_df["pred_label"].values

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0, labels=list(range(6)))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": dict(zip(FITZPATRICK_LABELS, per_class_f1.tolist())),
        "confusion_matrix": cm,
        "confusion_matrix_normalised": cm_norm,
        "classification_report": classification_report(
            y_true, y_pred,
            target_names=FITZPATRICK_LABELS,
            zero_division=0,
        ),
    }


def compute_fairness_metrics(results_df: pd.DataFrame) -> Dict:
    """
    Per-disease partition fairness analysis.

    Computes for each partition (three_partition_label):
      - Accuracy per FST class
      - Equitable Opportunity gap (max - min accuracy across FST classes)

    This surfaces whether the model is systematically biased on particular
    disease categories (e.g. inflammatory vs. non-inflammatory lesions).
    """
    fairness_results = {}
    partitions = results_df["three_partition"].dropna().unique()

    for partition in partitions:
        subset = results_df[results_df["three_partition"] == partition]
        if len(subset) < 10:
            continue

        partition_acc_per_class = {}
        for fst_idx in range(6):
            fst_subset = subset[subset["true_label"] == fst_idx]
            if len(fst_subset) == 0:
                partition_acc_per_class[FITZPATRICK_LABELS[fst_idx]] = None
                continue
            acc = accuracy_score(
                fst_subset["true_label"].values,
                fst_subset["pred_label"].values
            )
            partition_acc_per_class[FITZPATRICK_LABELS[fst_idx]] = round(acc, 4)

        valid_accs = [v for v in partition_acc_per_class.values() if v is not None]
        eo_gap = (max(valid_accs) - min(valid_accs)) if len(valid_accs) > 1 else None

        fairness_results[partition] = {
            "n_samples": len(subset),
            "accuracy_per_fst": partition_acc_per_class,
            "equitable_opportunity_gap": eo_gap,
            "overall_accuracy": accuracy_score(
                subset["true_label"].values, subset["pred_label"].values
            ),
        }

    return fairness_results


def compute_per_disease_confusion(results_df: pd.DataFrame, top_n: int = 20) -> Dict:
    """
    Per-disease confusion matrices (top_n most frequent diseases).
    Surfaces disease-specific systematic biases.
    """
    # Support both "label" (Fitzpatrick17k CSV) and "disease_label" column names
    label_col = "disease_label" if "disease_label" in results_df.columns else "label"
    top_diseases = (
        results_df[label_col]
        .value_counts()
        .head(top_n)
        .index.tolist()
    )
    per_disease_cm = {}
    for disease in top_diseases:
        subset = results_df[results_df[label_col] == disease]
        if len(subset) < 5:
            continue
        cm = confusion_matrix(
            subset["true_label"].values,
            subset["pred_label"].values,
            labels=list(range(6))
        )
        per_disease_cm[disease] = {
            "n": len(subset),
            "confusion_matrix": cm,
            "accuracy": accuracy_score(
                subset["true_label"].values, subset["pred_label"].values
            ),
        }
    return per_disease_cm


# ─────────────────────────────────────────────
# Ablation framework
# ─────────────────────────────────────────────

class AblationRunner:
    """
    Systematic ablation study manager.

    Supported ablation axes:
      1. Lesion masking:    none | lab | ycbcr | combined
      2. Input channels:    rgb | lab_channels | ycbcr_channels
      3. Layer freezing:    freeze_stem | freeze_stem+mid6 | unfreeze_all
      4. Loss variant:      standard_ce | label_smooth | ordinal
    """

    def __init__(self, results_dir: str = "./ablation_results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.ablation_records: List[Dict] = []

    def register_run(
        self,
        run_name: str,
        results_df: pd.DataFrame,
        config: Dict,
    ):
        """Register a completed ablation run."""
        metrics = compute_overall_metrics(results_df)
        record = {
            "run_name": run_name,
            "config": config,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class_f1": metrics["per_class_f1"],
        }
        self.ablation_records.append(record)
        logger.info(f"Ablation [{run_name}]: acc={metrics['accuracy']:.4f} macro_F1={metrics['macro_f1']:.4f}")
        return metrics

    def summary_table(self) -> pd.DataFrame:
        """Return ablation summary as a DataFrame sorted by macro_F1."""
        rows = []
        for r in self.ablation_records:
            row = {
                "run_name": r["run_name"],
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
            }
            row.update({f"f1_{k}": v for k, v in r["per_class_f1"].items()})
            row.update(r["config"])
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
        df.to_csv(self.results_dir / "ablation_summary.csv", index=False)
        return df


# ─────────────────────────────────────────────
# Baseline comparators
# ─────────────────────────────────────────────

def ita_baseline_predict(images_bgr: List[np.ndarray]) -> List[int]:
    """
    Individual Typology Angle (ITA) threshold baseline.

    ITA = arctan((L - 50) / b) * 180 / π    (from LAB colour space)
    Fitzpatrick scale approximation via ITA thresholds
    (Chardon et al. 1991; Del Bino et al. 2006):
      FST I:   ITA > 55°
      FST II:  28° < ITA ≤ 55°
      FST III: 10° < ITA ≤ 28°
      FST IV:  -10° < ITA ≤ 10°
      FST V:   -30° < ITA ≤ -10°
      FST VI:  ITA ≤ -30°
    """
    import cv2
    predictions = []
    for img_bgr in images_bgr:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Rescale OpenCV LAB: L in [0,100], b in [-127,127]
        L = lab[:, :, 0] * 100 / 255
        b = lab[:, :, 2] - 128
        ita = np.degrees(np.arctan2(L - 50, b + 1e-8)).mean()

        if ita > 55:
            pred = 0
        elif ita > 28:
            pred = 1
        elif ita > 10:
            pred = 2
        elif ita > -10:
            pred = 3
        elif ita > -30:
            pred = 4
        else:
            pred = 5
        predictions.append(pred)
    return predictions


def color_histogram_baseline(
    images_bgr: List,
    n_bins: int = 32,
    k_neighbors: int = 5,
    train_images: Optional[List] = None,
    train_labels: Optional[List[int]] = None,
) -> List[int]:
    """
    K-NN classifier on Lab colour histograms.
    Used as a simple feature-based baseline comparison.
    """
    import cv2
    from sklearn.neighbors import KNeighborsClassifier

    def extract_hist(img_bgr):
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        hists = []
        for c in range(3):
            h = cv2.calcHist([lab], [c], None, [n_bins], [0, 256])
            h = h.flatten() / (h.sum() + 1e-8)
            hists.append(h)
        return np.concatenate(hists)

    if train_images is None or train_labels is None:
        raise ValueError("Provide train_images and train_labels for KNN baseline.")

    X_train = np.array([extract_hist(img) for img in train_images])
    X_test = np.array([extract_hist(img) for img in images_bgr])

    knn = KNeighborsClassifier(n_neighbors=k_neighbors, metric="cosine")
    knn.fit(X_train, train_labels)
    return knn.predict(X_test).tolist()


# ─────────────────────────────────────────────
# Full evaluation report
# ─────────────────────────────────────────────

def generate_evaluation_report(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: str = "./evaluation_output",
    use_amp: bool = True,
) -> Dict:
    """
    Run full evaluation and save all results to output_dir.
    Returns complete metrics dict.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Running inference on test set...")
    results_df = run_inference(model, test_loader, device, use_amp)
    results_df.to_csv(output_path / "test_predictions.csv", index=False)

    logger.info("Computing metrics...")
    overall = compute_overall_metrics(results_df)
    fairness = compute_fairness_metrics(results_df)
    per_disease = compute_per_disease_confusion(results_df)

    # Save report
    report_path = output_path / "evaluation_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("FITZPATRICK SKIN TONE CLASSIFIER — EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write("OVERALL METRICS\n" + "-" * 40 + "\n")
        f.write(f"Accuracy:    {overall['accuracy']:.4f}\n")
        f.write(f"Macro-F1:    {overall['macro_f1']:.4f}\n")
        f.write(f"Weighted-F1: {overall['weighted_f1']:.4f}\n\n")

        f.write("PER-CLASS F1 (Fitzpatrick I–VI)\n" + "-" * 40 + "\n")
        for cls, f1 in overall["per_class_f1"].items():
            f.write(f"  {cls}: {f1:.4f}\n")
        f.write("\n")

        f.write("CLASSIFICATION REPORT\n" + "-" * 40 + "\n")
        f.write(overall["classification_report"] + "\n")

        f.write("CONFUSION MATRIX (Normalised)\n" + "-" * 40 + "\n")
        cm_norm = overall["confusion_matrix_normalised"]
        header = "         " + "  ".join([f"{l:>6}" for l in FITZPATRICK_LABELS])
        f.write(header + "\n")
        for i, row in enumerate(cm_norm):
            row_str = "  ".join([f"{v:6.3f}" for v in row])
            f.write(f"{FITZPATRICK_LABELS[i]:>8} {row_str}\n")
        f.write("\n")

        f.write("FAIRNESS ANALYSIS (by disease partition)\n" + "-" * 40 + "\n")
        for partition, metrics in fairness.items():
            f.write(f"\n  Partition: {partition} (n={metrics['n_samples']})\n")
            f.write(f"  Overall Acc: {metrics['overall_accuracy']:.4f}")
            if metrics["equitable_opportunity_gap"] is not None:
                f.write(f"  | EO Gap: {metrics['equitable_opportunity_gap']:.4f}")
            f.write("\n  Per-FST accuracy:\n")
            for fst, acc in metrics["accuracy_per_fst"].items():
                if acc is not None:
                    f.write(f"    {fst}: {acc:.4f}\n")

    logger.info(f"Evaluation report saved to {report_path}")

    # Save confusion matrices as numpy arrays
    np.save(output_path / "confusion_matrix.npy", overall["confusion_matrix"])
    np.save(output_path / "confusion_matrix_norm.npy", overall["confusion_matrix_normalised"])

    # Save fairness analysis as CSV
    fairness_rows = []
    for partition, metrics in fairness.items():
        row = {"partition": partition, "n_samples": metrics["n_samples"],
               "overall_accuracy": metrics["overall_accuracy"],
               "eo_gap": metrics["equitable_opportunity_gap"]}
        row.update({f"acc_{k}": v for k, v in metrics["accuracy_per_fst"].items()})
        fairness_rows.append(row)
    if fairness_rows:
        pd.DataFrame(fairness_rows).to_csv(output_path / "fairness_analysis.csv", index=False)

    return {
        "overall": overall,
        "fairness": fairness,
        "per_disease": per_disease,
        "results_df": results_df,
    }
