"""Полный пайплайн: ZIP -> разбиение -> предобработка -> детектор -> 4 угла -> JSON/картинки/метрики.

Примеры:
  python -m src.run --config configs/exp1.yaml                       # весь пайплайн
  python -m src.run --config configs/exp1.yaml --backend tatr        # Table Transformer
  python -m src.run --config configs/exp1.yaml --set preprocess.crop_border=false --tag nocrop
"""
import argparse
import copy
import json
import os
import platform
import random
import sys
import time
import numpy as np
import cv2
import yaml

from .data import ImageSource, make_splits
from .preprocess import prepare, to_original, split_spread
from .detectors import build_detector
from .metrics import evaluate, tune_threshold, average_precision


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "opencv": cv2.__version__, "pyyaml": yaml.__version__}
    for m in ("torch", "transformers", "timm", "PIL", "matplotlib"):
        try:
            mod = __import__(m)
            info[m] = getattr(mod, "__version__", "?")
        except ImportError:
            info[m] = None
    return info


def apply_overrides(cfg, items):
    for it in items or []:
        key, val = it.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = yaml.safe_load(val)


def draw(img, quads, scores, color=(0, 200, 0)):
    out = img.copy()
    t = max(2, img.shape[1] // 400)
    for q, s in zip(quads, scores):
        pts = np.asarray(q, np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, color, t, cv2.LINE_AA)
        for i, p in enumerate(np.asarray(q, np.int32)):
            cv2.circle(out, tuple(int(v) for v in p), t * 3, (0, 0, 255), -1)
            cv2.putText(out, ["TL", "TR", "BR", "BL"][i], (int(p[0]) + 6, int(p[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, t * 0.5, (255, 0, 0), t)
        cv2.putText(out, f"{s:.2f}", (int(q[0][0]), int(q[0][1]) - 6 - t * 8),
                    cv2.FONT_HERSHEY_SIMPLEX, t * 0.5, color, t)
    return out


def infer(src, names, detector, cfg):
    """Прогон детектора по списку страниц; координаты — в исходных пикселях."""
    res, t0 = {}, time.time()
    for k, n in enumerate(names):
        img = src.read(n)
        if img is None:                         # повреждённый файл
            res[n] = {"error": "decode_failed", "dets": []}
            continue
        parts, split_x = split_spread(img, cfg["preprocess"])
        sub_cfg = dict(cfg["preprocess"], crop_border=cfg["preprocess"].get("crop_border", True) and len(parts) == 1)
        dets_all = []
        for sub, (ox, oy), side in parts:
            prep = prepare(sub, sub_cfg)
            for d in detector.detect(prep, floor=cfg["postprocess"]["score_floor"]):
                q = to_original(d.quad, prep) + np.array([ox, oy], np.float32)
                dets_all.append((q, d.score, {**d.info, "page": side}))
        dets_all.sort(key=lambda t: -t[1])
        res[n] = {"shape": list(img.shape[:2]), "split_x": split_x, "dets": dets_all}
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(names)}  {(time.time() - t0) / (k + 1):.3f} s/page", flush=True)
    res["_time_per_page"] = (time.time() - t0) / max(1, len(names))
    return res


def to_records(res, gold, names):
    return [{"pred": [(q, s) for q, s, _ in res[n]["dets"]],
             "gt": [np.array(t, np.float32) for t in gold[n]["tables"]]}
            for n in names if n in gold and n in res and "error" not in res[n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1.yaml")
    ap.add_argument("--source"); ap.add_argument("--annotations")
    ap.add_argument("--backend"); ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", help="переопределения вида a.b.c=value")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max_pages", type=int, default=0, help="ограничить число тестовых страниц (для быстрой проверки)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.source: cfg["data"]["source"] = a.source
    if a.annotations: cfg["data"]["annotations"] = a.annotations
    if a.backend: cfg["model"]["backend"] = a.backend
    apply_overrides(cfg, a.set)
    tag = a.tag or cfg["model"]["backend"]
    out = os.path.join(a.out, tag)
    os.makedirs(os.path.join(out, "vis"), exist_ok=True)
    set_seed(cfg["seed"])

    # 1. данные и разбиение
    src = ImageSource(cfg["data"]["source"])
    names = src.list()[: cfg["data"].get("n_pages") or None]
    split_file = os.path.join(a.out, "splits.json")
    splits = None
    if os.path.exists(split_file):
        splits = json.load(open(split_file, encoding="utf-8"))
        known = set(names)
        if not all(n in known for v in splits.values() for n in v):   # старый/чужой файл разбиения
            print("splits.json не соответствует данным — пересоздаю")
            splits = None
    if splits is None:
        splits = make_splits(names, cfg["data"]["split"], cfg["seed"])
        json.dump(splits, open(split_file, "w", encoding="utf-8"), ensure_ascii=False)
    print({k: len(v) for k, v in splits.items()}, "pages")

    gold = {}
    if cfg["data"].get("annotations") and os.path.exists(cfg["data"]["annotations"]):
        gold = json.load(open(cfg["data"]["annotations"], encoding="utf-8"))

    # 2. модель
    detector = build_detector(cfg["model"])
    summary = {"experiment": cfg["experiment"], "tag": tag, "backend": cfg["model"]["backend"],
               "splits": {k: len(v) for k, v in splits.items()}}

    # 3. настройка порога на val и оценка на test
    thr = cfg["postprocess"].get("default_thr", {}).get(cfg["model"]["backend"], 0.5)   # если нет разметки для val
    val_names = [n for n in splits["val"] if n in gold]
    if val_names:
        val_res = infer(src, val_names, detector, cfg)
        thr, rows = tune_threshold(to_records(val_res, gold, val_names),
                                   cfg["postprocess"]["thr_grid"], cfg["eval"]["iou_thr"])
        summary["val_curve"] = [{k: r[k] for k in ("thr", "precision", "recall", "f1")} for r in rows]
    summary["threshold"] = thr
    print("score threshold:", thr)

    test_names = splits["test"][: a.max_pages] if a.max_pages else splits["test"]
    test_res = infer(src, test_names, detector, cfg)
    summary["sec_per_page"] = test_res.pop("_time_per_page")
    if gold:
        recs = to_records(test_res, gold, test_names)
        summary["test"] = evaluate(recs, thr, cfg["eval"]["iou_thr"])
        summary["test"]["AP@0.5"] = average_precision(recs, cfg["eval"]["iou_thr"])
        summary["test"]["n_pages_labeled"] = len(recs)
        summary["test"]["n_gt_tables"] = sum(len(r["gt"]) for r in recs)

    # 4. выходные файлы: JSON с 4 углами + визуализация
    pred_json = {}
    for n, r in test_res.items():
        tabs = [{"corners": {"TL": q[0].round(1).tolist(), "TR": q[1].round(1).tolist(),
                             "BR": q[2].round(1).tolist(), "BL": q[3].round(1).tolist()},
                 "score": round(float(s), 4), **info}
                for q, s, info in r["dets"] if s >= thr]
        pred_json[n] = {"has_table": bool(tabs), "tables": tabs, **({"error": r["error"]} if "error" in r else {})}
    json.dump(pred_json, open(os.path.join(out, "predictions.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    with_t = sorted([n for n in test_names if pred_json[n]["has_table"]],
                    key=lambda n: -max(t["score"] for t in pred_json[n]["tables"]))
    without = [n for n in test_names if not pred_json[n]["has_table"]]
    vis_names = with_t[: cfg["eval"]["n_visualize"] // 2] + without[: cfg["eval"]["n_visualize"] // 2]
    tiles = []
    for n in vis_names:
        img = src.read(n)
        keep = [(q, s_) for q, s_, _ in test_res[n]["dets"] if s_ >= thr]
        vis = draw(img, [q for q, _ in keep], [s_ for _, s_ in keep])
        sx = test_res[n].get("split_x")
        if sx is not None:                       # линия разреза разворота
            cv2.line(vis, (int(sx), 0), (int(sx), vis.shape[0]), (255, 160, 0), max(2, vis.shape[1] // 600))
        cv2.imwrite(os.path.join(out, "vis", os.path.splitext(os.path.basename(n))[0] + ".jpg"), vis)
        tiles.append(cv2.resize(vis, (int(700 * vis.shape[1] / vis.shape[0]), 700)))
    if tiles:                                    # монтаж 3 в ряд для вставки в отчёт
        W = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles[:6]]
        rows = [np.hstack(tiles[i:i + 3] + [np.full_like(tiles[0], 255)] * (3 - len(tiles[i:i + 3]))) for i in range(0, len(tiles), 3)]
        cv2.imwrite(os.path.join(out, "montage.jpg"), np.vstack(rows))
    scores = [t["score"] for n in test_names for t in pred_json[n]["tables"]]
    summary["stats"] = {"pages": len(test_names), "pages_with_tables": len(with_t),
                        "share_with_tables": len(with_t) / max(1, len(test_names)),
                        "tables_total": len(scores), "mean_score": float(np.mean(scores)) if scores else 0.0,
                        "decode_errors": sum(1 for n in test_names if "error" in pred_json[n])}

    summary["env"] = env_info()
    summary["config"] = cfg
    json.dump(summary, open(os.path.join(out, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if "test" in summary:
        t = summary["test"]
        print(f"TEST  P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f} "
              f"AP50={t['AP@0.5']:.3f} corner_err={t['corner_err']:.4f}  page-F1={t['page']['f1']:.3f}")
    st = summary["stats"]
    print(f"STATS pages={st['pages']} with_tables={st['pages_with_tables']} ({st['share_with_tables']:.1%}) "
          f"tables={st['tables_total']} mean_score={st['mean_score']:.3f} errors={st['decode_errors']} "
          f"sec/page={summary['sec_per_page']:.3f} thr={thr}")
    print("saved to", out)


if __name__ == "__main__":
    main()
