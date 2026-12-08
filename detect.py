"""The 'AI logic': simple rule-based dual verification with NumPy."""
import numpy as np
from scipy import ndimage


def remove_small(mask, min_pixels):
    """Drop tiny isolated blobs (noise)."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    keep = np.isin(labels, np.where(sizes >= min_pixels)[0] + 1)
    return keep


def detect(ndvi_b, ndvi_a, sar_b, sar_a, t_sar=2.0, t_ndvi=0.25,
           forest=0.6, min_pixels=50):
    d_sar = sar_a - sar_b          # negative = radar backscatter dropped (dB)
    d_ndvi = ndvi_a - ndvi_b       # negative = vegetation dropped
    was_forest = ndvi_b > forest

    sar_flag = was_forest & (d_sar < -t_sar)
    ndvi_flag = was_forest & (d_ndvi < -t_ndvi)
    fused = sar_flag & ndvi_flag   # DUAL VERIFICATION

    return {
        "sar_only": remove_small(sar_flag, min_pixels),
        "ndvi_only": remove_small(ndvi_flag, min_pixels),
        "fused": remove_small(fused, min_pixels),
    }


def score(pred, truth):
    """Precision / recall / F1 against a known truth mask."""
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn}
