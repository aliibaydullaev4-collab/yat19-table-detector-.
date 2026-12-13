"""Метрики локализации таблиц: детекция по IoU четырёхугольников, уровень страницы, ошибка углов."""
import numpy as np
from .corners import quad_iou, order_corners


def match(preds, gts, iou_thr=0.5):
    """Жадное сопоставление по убыванию score. preds: [(quad, score)], gts: [quad]."""
    used, pairs = set(), []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = quad_iou(preds[pi][0], g)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= iou_thr:
            used.add(bj)
            pairs.append((pi, bj, best))
    return pairs


def corner_error(pred, gt):
    p, g = order_corners(pred), order_corners(gt)
    diag = np.linalg.norm(g[2] - g[0])
    return float(np.mean(np.linalg.norm(p - g, axis=1)) / max(diag, 1e-6))


def evaluate(records, thr, iou_thr=0.5):
    """records: [{'pred': [(quad, score)], 'gt': [quad]}]"""
    tp = fp = fn = 0
    errs, ious = [], []
    pg = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for r in records:
        preds = [(q, s) for q, s in r["pred"] if s >= thr]
        pairs = match(preds, r["gt"], iou_thr)
        tp += len(pairs); fp += len(preds) - len(pairs); fn += len(r["gt"]) - len(pairs)
        for pi, gj, v in pairs:
            ious.append(v); errs.append(corner_error(preds[pi][0], r["gt"][gj]))
        has_p, has_g = len(preds) > 0, len(r["gt"]) > 0
        pg["tp" if has_p and has_g else "fp" if has_p else "fn" if has_g else "tn"] += 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    pP = pg["tp"] / (pg["tp"] + pg["fp"]) if pg["tp"] + pg["fp"] else 0.0
    pR = pg["tp"] / (pg["tp"] + pg["fn"]) if pg["tp"] + pg["fn"] else 0.0
    pF = 2 * pP * pR / (pP + pR) if pP + pR else 0.0
    return {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "precision": P, "recall": R, "f1": F,
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "corner_err": float(np.mean(errs)) if errs else float("nan"),
            "page": {**pg, "precision": pP, "recall": pR, "f1": pF,
                     "accuracy": (pg["tp"] + pg["tn"]) / max(1, len(records))}}


def average_precision(records, iou_thr=0.5):
    """AP@IoU (all-point interpolation) по всем предсказаниям набора."""
    allp = []
    n_gt = sum(len(r["gt"]) for r in records)
    for ri, r in enumerate(records):
        pairs = {pi: v for pi, _, v in match(r["pred"], r["gt"], iou_thr)}
        for pi, (q, s) in enumerate(r["pred"]):
            allp.append((s, pi in pairs))
    if n_gt == 0 or not allp:
        return 0.0
    allp.sort(key=lambda t: -t[0])
    tps = np.cumsum([t[1] for t in allp]); fps = np.cumsum([not t[1] for t in allp])
    rec = tps / n_gt; prec = tps / np.maximum(tps + fps, 1)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def tune_threshold(records, grid, iou_thr=0.5):
    """Выбор порога score по максимуму F1 на валидации."""
    rows = [evaluate(records, t, iou_thr) for t in grid]
    fmax = max(r["f1"] for r in rows)
    plateau = [r for r in rows if r["f1"] >= fmax - 1e-9]       # все пороги с максимальным F1
    best = plateau[len(plateau) // 2]                            # берём середину плато — устойчивее
    return best["thr"], rows
