import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate(labels, masks, maps, image_threshold, pixel_threshold):
    scores = maps.max(axis=(1, 2))
    pred = scores > image_threshold
    binary = maps > pixel_threshold
    tp = int(np.logical_and(binary, masks).sum())
    fp = int(np.logical_and(binary, ~masks).sum())
    fn = int(np.logical_and(~binary, masks).sum())
    tn, ifp, ifn, itp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    result = {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_ap": float(average_precision_score(labels, scores)),
        "image_precision": float(precision_score(labels, pred, zero_division=0)),
        "image_recall": float(recall_score(labels, pred, zero_division=0)),
        "image_f1": float(f1_score(labels, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(ifp),
        "fn": int(ifn),
        "tp": int(itp),
        "pixel_auroc": float(roc_auc_score(masks.ravel(), maps.ravel())),
        "pixel_ap": float(average_precision_score(masks.ravel(), maps.ravel())),
        "pixel_dice": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "pixel_iou": float(tp / max(tp + fp + fn, 1)),
    }
    return result, scores, pred
