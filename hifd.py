import os
import logging
from collections import Counter
import numpy as np
import scipy.io as sio
from scipy.signal import stft as scipy_stft
from skimage.transform import resize as sk_resize
from sklearn.metrics import roc_auc_score, average_precision_score

log = logging.getLogger("fall")

DATA_ROOT = os.getenv("HIFD_ROOT", "hifd_repo")
CNN_INPUT_SHAPE = (28, 28)
N_FOLDS = 7
WINDOW_SIZE, STEP_SIZE, WINDOW_NUMBER, BASELINE_N = 200, 100, 4, 3
STFT_NPERSEG, STFT_NOVERLAP = 50, 25
SUBJECTS = [f"subject_{i:02d}" for i in range(1, 22)]
CASE_TO_FILE = {
    0: ("fall", "fall1"), 1: ("fall", "fall2"), 2: ("fall", "fall3"),
    3: ("fall", "fall4"), 4: ("fall", "fall5"), 5: ("fall", "fall6"),
    6: ("non-fall", "teeth"), 7: ("non-fall", "zip"), 8: ("non-fall", "clap"),
    9: ("non-fall", "bed"), 10: ("non-fall", "cloth"), 11: ("non-fall", "wash"),
    12: ("non-fall", "hair"), 13: ("non-fall", "eat"), 14: ("non-fall", "write"),
    15: ("non-fall", "shoe"), 16: ("non-fall", "walk"), 17: ("non-fall", "chair"),
    18: ("non-fall", "stair"),
}
FALL_CASES = set(range(6))
CASE_NAMES = {c: f[1] for c, f in CASE_TO_FILE.items()}
EXPECTED_COUNTS = {0: 21, 1: 21, 2: 21, 3: 12, 4: 13, 5: 16, 6: 21, 7: 21, 8: 21, 9: 19,
                   10: 21, 11: 21, 12: 15, 13: 13, 14: 11, 15: 21, 16: 21, 17: 21, 18: 19}
def _load(subject, case):
    cat, fname = CASE_TO_FILE[case]
    path = os.path.join(DATA_ROOT, subject, cat, fname + ".mat")
    if not os.path.exists(path):
        return None
    mat = sio.loadmat(path)
    return {k: mat[k].ravel().astype(np.float64) for k in ("w", "x", "y", "z", "ax", "ay", "az")}


def build_dataset():
    records, missing, short, nonfinite, norm_dev = [], 0, 0, 0, 0.0
    start = (WINDOW_NUMBER - 1) * STEP_SIZE
    for subject in SUBJECTS:
        for case in range(19):
            raw = _load(subject, case)
            if raw is None:
                missing += 1
                continue
            if not all(np.isfinite(v).all() for v in raw.values()):
                nonfinite += 1
                log.warning("%s/case%d: non-finite values, skipped", subject, case)
                continue
            n = len(raw["w"])
            if start + WINDOW_SIZE > n:
                short += 1
                log.warning("%s/case%d: %d samples, window unreachable, skipped", subject, case, n)
                continue
            norm_dev = max(norm_dev, float(np.abs(np.sqrt(sum(raw[k] ** 2 for k in "wxyz")) - 1).max()))
            win = {k: v[start:start + WINDOW_SIZE].copy() for k, v in raw.items()}
            qc = {k: win[k] - win[k][:BASELINE_N].mean() for k in "wxyz"}
            records.append({
                "subject": subject, "case": case, "case_name": CASE_NAMES[case], "is_fall": case in FALL_CASES,
                "mqv": np.sqrt(sum(qc[k] ** 2 for k in "wxyz")),
                "acc": np.stack([win["ax"], win["ay"], win["az"]]),
            })
    log.info("Built %d records | missing %d | short %d | non-finite %d | max unit-norm dev %.1e",
             len(records), missing, short, nonfinite, norm_dev)
    return records


def validate_dataset(records):
    tally = Counter(r["case"] for r in records)
    bad = [c for c in range(19) if tally.get(c, 0) != EXPECTED_COUNTS[c]]
    n_fall = sum(r["is_fall"] for r in records)
    log.info("fall=%d (paper 104) non-fall=%d (paper 245) total=%d (paper 349)", n_fall, len(records) - n_fall, len(records))
    assert (n_fall, len(records) - n_fall) == (104, 245) and not bad, f"count mismatch in cases {bad}"
    log.info("VALIDATION PASSED: composition matches Fig. 2")


def minmax(img):
    lo, hi = img.min(), img.max()
    return np.zeros_like(img) if hi - lo < 1e-12 else (img - lo) / (hi - lo)


def stft_magnitude(sig):
    return np.abs(scipy_stft(sig, window="hann", nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP)[2])


def stft_centers(n_cols):
    return np.arange(n_cols) * (STFT_NPERSEG - STFT_NOVERLAP)


def align_stft(stft_img, length):
    tc = stft_centers(stft_img.shape[1])
    t = np.arange(length)
    assert tc[0] <= t[0] and tc[-1] >= t[-1]
    return np.stack([np.interp(t, tc, row) for row in stft_img])


def to_cnn_input(fused):
    return sk_resize(fused, CNN_INPUT_SHAPE, anti_aliasing=True, preserve_range=True).astype(np.float32)
def subject_folds(records):
    subs = sorted({r["subject"] for r in records})
    perm = np.random.RandomState(0).permutation(len(subs))
    return [[subs[i] for i in g] for g in np.array_split(perm, N_FOLDS)]


def lf_metrics(s, y, thr):
    pred = s <= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    rec, spec, prec = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    return {"auroc": float(roc_auc_score(y, -s)), "auprc": float(average_precision_score(y, -s)),
            "balanced_acc": 0.5 * (rec + spec), "recall": rec, "specificity": spec, "precision": prec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12), "accuracy": (tp + tn) / len(y),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}

