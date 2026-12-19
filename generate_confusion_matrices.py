import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
)

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    tf = None
    HAS_TF = False

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    if HAS_TF:
        Interpreter = tf.lite.Interpreter
    else:
        raise ImportError("Install either ai-edge-litert or tensorflow to run TFLite inference.")

# ==========================================
# ALL 27 ACTIVE FORMCHECK EXERCISES
# ==========================================
EXERCISES = [
    # Fit3D RGB (12)
    "pushup", "burpees", "mule_kick", "dumbbell_reverse_lunge",
    "dumbbell_overhead_shoulder_press", "dumbbell_hammer_curls",
    "band_pull_apart", "barbell_row", "deadlift",
    "dumbbell_biceps_curls", "overhead_trap_raises", "side_lateral_raise",
    # Custom Web Video (15)
    "pullup", "sit_up", "decline_pushup", "renegade_row", "good_morning",
    "standing_overhead_extension", "dumbbell_kickback", "floor_skull_crusher",
    "plank_triceps_extension", "seated_knee_tucks", "lying_leg_raise",
    "reverse_curl", "concentration_curl", "tricep_dips", "squat",
]

OUTPUT_DIR = os.path.join("documentation", "confusion_matrices", "tflite")
SUMMARY_CSV = os.path.join("documentation", "confusion_matrices", "chapter4_evaluation_summary.csv")


def twin_safe_split(X, y, test_size=0.2):
    """Exact twin-safe split (seed=42, chunk_size=6) returning original indices too."""
    np.random.seed(42)
    good_idx = np.where(y == 1)[0]
    bad_idx = np.where(y == 0)[0]

    def shuffle_in_chunks(indices, chunk_size=6):
        chunks = [indices[i:i + chunk_size] for i in range(0, len(indices), chunk_size)]
        np.random.shuffle(chunks)
        return np.concatenate(chunks) if chunks else np.array([], dtype=int)

    good_idx_mixed = shuffle_in_chunks(good_idx)
    bad_idx_mixed = shuffle_in_chunks(bad_idx)

    good_split = int(len(good_idx_mixed) * (1 - test_size))
    bad_split = int(len(bad_idx_mixed) * (1 - test_size))

    train_idx = np.concatenate([good_idx_mixed[:good_split], bad_idx_mixed[:bad_split]])
    test_idx = np.concatenate([good_idx_mixed[good_split:], bad_idx_mixed[bad_split:]])

    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], train_idx, test_idx


def load_dataset(exercise):
    x_path = os.path.join("dataset", f"train_{exercise}_X.npy")
    y_path = os.path.join("dataset", f"train_{exercise}_y.npy")
    if not os.path.exists(x_path):
        x_path = os.path.join("dataset", f"{exercise}_X.npy")
        y_path = os.path.join("dataset", f"{exercise}_y.npy")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        return None, None
    X = np.load(x_path)
    y = np.load(y_path)
    if X.ndim == 4 and X.shape[1] == 3:
        X = np.transpose(X, (0, 2, 3, 1))
    return X, y


def classify_bad_origins(y_full, subset_idx):
    """
    Both prepare_fit3d_data.py and prepare_raw_video.py append samples in strict order:
      1. Real Bad reps (label=0) -> original indices < first_good_idx
      2. Good reps (label=1)     -> starting at first_good_idx
      3. Synthetic Bad reps (0)  -> appended after Good reps (indices >= first_good_idx)
    """
    good_positions = np.where(y_full == 1)[0]
    first_good_idx = int(good_positions[0]) if len(good_positions) > 0 else len(y_full)
    y_sub = y_full[subset_idx]
    is_good = (y_sub == 1)
    is_real_bad = (y_sub == 0) & (subset_idx < first_good_idx)
    is_synth_bad = (y_sub == 0) & (subset_idx >= first_good_idx)
    return is_good, is_real_bad, is_synth_bad


def predict_tflite(model_path, X_arr):
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_idx = interpreter.get_input_details()[0]["index"]
    output_idx = interpreter.get_output_details()[0]["index"]

    probs_list = []
    for sample in X_arr:
        interpreter.set_tensor(input_idx, np.expand_dims(sample.astype(np.float32), axis=0))
        interpreter.invoke()
        probs_list.append(interpreter.get_tensor(output_idx)[0].copy())
    probs = np.array(probs_list, dtype=np.float32)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def predict_savedmodel(backend_path, X_arr):
    """Scores the full-precision (FP32) TensorFlow SavedModel for quantization parity."""
    if not HAS_TF or not os.path.exists(backend_path):
        return None, None
    try:
        loaded = tf.saved_model.load(backend_path)
        x_tensor = tf.constant(X_arr.astype(np.float32))
        if hasattr(loaded, "signatures") and "serving_default" in loaded.signatures:
            infer = loaded.signatures["serving_default"]
            input_key = list(infer.structured_input_signature[1].keys())[0]
            out_dict = infer(**{input_key: x_tensor})
            probs = list(out_dict.values())[0].numpy()
        else:
            probs = loaded(x_tensor, training=False).numpy()
        preds = np.argmax(probs, axis=1)
        return preds, probs
    except Exception as exc:
        print(f"  [WARN] Could not score SavedModel at {backend_path}: {exc}")
        return None, None


def fmt_pct(val):
    return f"{val:.2%}" if val is not None else "N/A"


def evaluate_and_plot(exercise):
    tflite_path = os.path.join("models", "tflite", f"st_gcn_{exercise}.tflite")
    backend_path = os.path.join("models", "backend", f"st_gcn_{exercise}")

    if not os.path.exists(tflite_path):
        print(f"[SKIP] TFLite model not found: {tflite_path}")
        return None

    X_full, y_full = load_dataset(exercise)
    if X_full is None:
        print(f"[SKIP] Dataset missing for: {exercise}")
        return None

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test, train_idx, test_idx = twin_safe_split(X_full, y_full, test_size=0.2)

    # 1. TFLite predictions
    test_preds, test_probs = predict_tflite(tflite_path, X_test)
    train_preds, _ = predict_tflite(tflite_path, X_train)

    test_acc = float(accuracy_score(y_test, test_preds))
    train_acc = float(accuracy_score(y_train, train_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, test_preds, labels=[0, 1], zero_division=0
    )

    # 2. Real vs. Synthetic Bad breakdown
    _, tr_real_bad, tr_synth_bad = classify_bad_origins(y_full, train_idx)
    te_good, te_real_bad, te_synth_bad = classify_bad_origins(y_full, test_idx)

    n_test_good = int(np.sum(te_good))
    n_test_real_bad = int(np.sum(te_real_bad))
    n_test_synth_bad = int(np.sum(te_synth_bad))
    n_train_real_bad = int(np.sum(tr_real_bad))
    n_train_synth_bad = int(np.sum(tr_synth_bad))

    good_recall = float(np.mean(test_preds[te_good] == 1)) if n_test_good > 0 else None
    real_bad_recall = float(np.mean(test_preds[te_real_bad] == 0)) if n_test_real_bad > 0 else None
    synth_bad_recall = float(np.mean(test_preds[te_synth_bad] == 0)) if n_test_synth_bad > 0 else None

    real_only_mask = te_good | te_real_bad
    real_only_acc = (
        float(accuracy_score(y_test[real_only_mask], test_preds[real_only_mask]))
        if n_test_real_bad > 0 else None
    )

    # 3. Full-precision SavedModel vs. TFLite parity check
    fp32_preds, fp32_probs = predict_savedmodel(backend_path, X_test)
    if fp32_preds is not None:
        fp32_test_acc = float(accuracy_score(y_test, fp32_preds))
        acc_delta = test_acc - fp32_test_acc
        pred_agreement = float(np.mean(test_preds == fp32_preds))
        max_prob_diff = float(np.max(np.abs(test_probs - fp32_probs)))
    else:
        fp32_test_acc = acc_delta = pred_agreement = max_prob_diff = None

    # 4. Confusion matrix plot
    cm = confusion_matrix(y_test, test_preds, labels=[0, 1])
    report = classification_report(
        y_test, test_preds, labels=[0, 1],
        target_names=["Bad Form (0)", "Good Form (1)"], zero_division=0
    )

    plt.figure(figsize=(6.4, 5.4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Bad Form", "Good Form"],
        yticklabels=["Bad Form", "Good Form"], cbar=False
    )
    subtitle = f"Train: {train_acc:.2%} | Test: {test_acc:.2%}"
    if real_bad_recall is not None:
        subtitle += f"\nReal Bad Recall: {real_bad_recall:.2%} ({n_test_real_bad} real / {n_test_synth_bad} synth)"
    else:
        subtitle += f"\nTest Bad: 0 real / {n_test_synth_bad} synthetic"
    plt.title(f"TFLITE | {exercise.replace('_', ' ').title()}\n{subtitle}", fontsize=11, pad=12)
    plt.xlabel("Predicted Label", fontsize=10)
    plt.ylabel("True Label", fontsize=10)
    plt.tight_layout()

    png_path = os.path.join(OUTPUT_DIR, f"{exercise}_tflite_confusion_matrix.png")
    txt_path = os.path.join(OUTPUT_DIR, f"{exercise}_tflite_report.txt")
    plt.savefig(png_path, dpi=300)
    plt.close()

    # 5. Detailed per-exercise text report
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Exercise: {exercise.replace('_', ' ').title()} (TFLITE)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Training Accuracy (TFLite):     {train_acc:.2%}\n")
        f.write(f"Test Accuracy (TFLite Overall): {test_acc:.2%}\n")
        f.write(f"Test Samples:                   {len(y_test)} "
                f"(Good={n_test_good}, Real Bad={n_test_real_bad}, Synth Bad={n_test_synth_bad})\n")
        f.write(f"Train Bad Composition:          Real Bad={n_train_real_bad}, Synth Bad={n_train_synth_bad}\n\n")

        f.write("--- Real vs. Synthetic Bad Form Breakdown (Test Set) ---\n")
        f.write(f"Test Good Recall:               {fmt_pct(good_recall)} (n={n_test_good})\n")
        f.write(f"Test Real Bad Recall:           {fmt_pct(real_bad_recall)} (n={n_test_real_bad})\n")
        f.write(f"Test Synthetic Bad Recall:      {fmt_pct(synth_bad_recall)} (n={n_test_synth_bad})\n")
        f.write(f"Real-Only Test Accuracy:        {fmt_pct(real_only_acc)} (Good + Real Bad only)\n\n")

        f.write("--- Full-Precision SavedModel vs. Quantized TFLite Parity ---\n")
        f.write(f"SavedModel (FP32) Test Acc:     {fmt_pct(fp32_test_acc)}\n")
        f.write(f"TFLite (Quantized) Test Acc:    {test_acc:.2%}\n")
        f.write(f"Accuracy Delta (TFLite - FP32): {f'{acc_delta:+.2%}' if acc_delta is not None else 'N/A'}\n")
        f.write(f"Prediction Agreement:           {fmt_pct(pred_agreement)}\n")
        f.write(f"Max Softmax Prob Diff:          {f'{max_prob_diff:.5f}' if max_prob_diff is not None else 'N/A'}\n\n")

        f.write("--- Sklearn Classification Report (Overall Test Set) ---\n")
        f.write(report)
        f.write(f"\nConfusion Matrix (rows=True [Bad, Good], cols=Pred [Bad, Good]):\n{cm}\n")

    print(
        f"[OK] {exercise:32s} | Test: {test_acc:6.2%} | "
        f"RealBad: {fmt_pct(real_bad_recall):>7s} (n={n_test_real_bad:3d}) | "
        f"SynthBad: {fmt_pct(synth_bad_recall):>7s} (n={n_test_synth_bad:3d}) | "
        f"FP32: {fmt_pct(fp32_test_acc):>7s} | Agree: {fmt_pct(pred_agreement):>7s}"
    )

    return {
        "exercise": exercise,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "test_good_n": n_test_good,
        "test_real_bad_n": n_test_real_bad,
        "test_synth_bad_n": n_test_synth_bad,
        "train_acc": train_acc,
        "tflite_test_acc": test_acc,
        "bad_precision": float(prec[0]),
        "bad_recall": float(rec[0]),
        "bad_f1": float(f1[0]),
        "good_precision": float(prec[1]),
        "good_recall": float(rec[1]),
        "good_f1": float(f1[1]),
        "real_bad_recall": real_bad_recall,
        "synth_bad_recall": synth_bad_recall,
        "real_only_test_acc": real_only_acc,
        "fp32_test_acc": fp32_test_acc,
        "tflite_minus_fp32": acc_delta,
        "fp32_tflite_agreement": pred_agreement,
        "max_prob_diff": max_prob_diff,
    }


def save_summary_csv(rows):
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    fieldnames = [
        "exercise", "train_samples", "test_samples",
        "test_good_n", "test_real_bad_n", "test_synth_bad_n",
        "train_acc", "tflite_test_acc",
        "bad_precision", "bad_recall", "bad_f1",
        "good_precision", "good_recall", "good_f1",
        "real_bad_recall", "synth_bad_recall", "real_only_test_acc",
        "fp32_test_acc", "tflite_minus_fp32", "fp32_tflite_agreement", "max_prob_diff",
    ]

    def _mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    def _fmt_row(r):
        out = {}
        for k in fieldnames:
            v = r[k]
            if v is None:
                out[k] = "N/A"
            elif isinstance(v, float):
                out[k] = f"{v:.4f}"
            else:
                out[k] = v
        return out

    summary_row = {
        "exercise": "MEAN / TOTAL",
        "train_samples": sum(r["train_samples"] for r in rows),
        "test_samples": sum(r["test_samples"] for r in rows),
        "test_good_n": sum(r["test_good_n"] for r in rows),
        "test_real_bad_n": sum(r["test_real_bad_n"] for r in rows),
        "test_synth_bad_n": sum(r["test_synth_bad_n"] for r in rows),
        "train_acc": _mean("train_acc"),
        "tflite_test_acc": _mean("tflite_test_acc"),
        "bad_precision": _mean("bad_precision"),
        "bad_recall": _mean("bad_recall"),
        "bad_f1": _mean("bad_f1"),
        "good_precision": _mean("good_precision"),
        "good_recall": _mean("good_recall"),
        "good_f1": _mean("good_f1"),
        "real_bad_recall": _mean("real_bad_recall"),
        "synth_bad_recall": _mean("synth_bad_recall"),
        "real_only_test_acc": _mean("real_only_test_acc"),
        "fp32_test_acc": _mean("fp32_test_acc"),
        "tflite_minus_fp32": _mean("tflite_minus_fp32"),
        "fp32_tflite_agreement": _mean("fp32_tflite_agreement"),
        "max_prob_diff": _mean("max_prob_diff"),
    }

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(_fmt_row(r))
        writer.writerow(_fmt_row(summary_row))

    print(f"\nSaved Chapter 4 summary table -> {SUMMARY_CSV}")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else EXERCISES
    results = []
    for ex in targets:
        res = evaluate_and_plot(ex)
        if res is not None:
            results.append(res)

    if results:
        save_summary_csv(results)
        avg_test = np.mean([r["tflite_test_acc"] for r in results])
        real_accs = [r["real_only_test_acc"] for r in results if r["real_only_test_acc"] is not None]
        agrees = [r["fp32_tflite_agreement"] for r in results if r["fp32_tflite_agreement"] is not None]
        print(f"Completed {len(results)}/{len(targets)} exercises | Mean TFLite Test Acc: {avg_test:.2%}")
        if real_accs:
            print(f"Mean Real-Only Test Acc (across {len(real_accs)} exercises with real bad clips): {np.mean(real_accs):.2%}")
        if agrees:
            print(f"Mean SavedModel vs. TFLite Agreement: {np.mean(agrees):.2%}")