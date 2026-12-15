"""Обработка ВСЕГО ZIP-пакета YAT-19 (~5000 страниц): найти страницы с таблицами
и для каждой таблицы получить четыре угловые точки (TL, TR, BR, BL).

В отличие от src.run (оценка на test-части), этот скрипт обходит все страницы и сохраняет:
  results/<tag>/tables_all.json         все страницы: has_table + 4 угла каждой таблицы
  results/<tag>/pages_with_tables.csv   список страниц с таблицами (имя, число таблиц, макс. уверенность)
  results/<tag>/labels_prefill.json     те же таблицы в формате gold_tables.json (для ручной проверки/правки)
  results/<tag>/summary.json            статистика, порог, конфиг, версии
  results/<tag>/vis_tables/*.jpg        страницы с нарисованными углами (первые --max_vis по уверенности)
  results/<tag>/montage_tables.jpg      монтаж примеров для отчёта

Примеры:
  python -m src.detect_all --source data/yat19_subset.zip --backend grid --tag all_grid
  python -m src.detect_all --source data/yat19_subset.zip --backend tatr --tag all_tatr --thr 0.7
Запуск можно прервать и повторить: уже обработанные страницы берутся из results/<tag>/_cache.json.
"""
import argparse
import csv
import json
import os
import time
import cv2
import numpy as np
import yaml

from .data import ImageSource
from .preprocess import prepare, to_original, split_spread
from .detectors import build_detector
from .run import draw, set_seed, env_info


def detect_page(img, detector, cfg):
    """Все детекции на странице (с учётом разворотов); координаты в пикселях исходного кадра."""
    parts, split_x = split_spread(img, cfg["preprocess"])
    sub_cfg = dict(cfg["preprocess"],
                   crop_border=cfg["preprocess"].get("crop_border", True) and len(parts) == 1)
    dets = []
    for sub, (ox, oy), side in parts:
        prep = prepare(sub, sub_cfg)
        for d in detector.detect(prep, floor=cfg["postprocess"]["score_floor"]):
            q = to_original(d.quad, prep) + np.array([ox, oy], np.float32)
            dets.append({"quad": q.round(1).tolist(), "score": round(float(d.score), 4),
                         "info": {**d.info, "page": side}})
    dets.sort(key=lambda t: -t["score"])
    return {"shape": list(img.shape[:2]), "split_x": split_x, "dets": dets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1.yaml")
    ap.add_argument("--source"); ap.add_argument("--backend"); ap.add_argument("--tag", default="")
    ap.add_argument("--thr", type=float, help="порог уверенности (по умолчанию из конфига или из --thr_from)")
    ap.add_argument("--thr_from", help="metrics.json запуска src.run с разметкой: взять оттуда подобранный порог")
    ap.add_argument("--set", nargs="*", help="переопределения вида a.b.c=value")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max_pages", type=int, default=0, help="только первые N страниц (быстрая проверка)")
    ap.add_argument("--max_vis", type=int, default=300, help="сколько картинок с таблицами сохранить")
    a = ap.parse_args()

    from .run import apply_overrides
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.source: cfg["data"]["source"] = a.source
    if a.backend: cfg["model"]["backend"] = a.backend
    apply_overrides(cfg, a.set)
    backend = cfg["model"]["backend"]
    tag = a.tag or f"all_{backend}"
    out = os.path.join(a.out, tag)
    os.makedirs(os.path.join(out, "vis_tables"), exist_ok=True)
    set_seed(cfg["seed"])

    thr = a.thr
    if thr is None and a.thr_from:
        thr = json.load(open(a.thr_from, encoding="utf-8"))["threshold"]
    if thr is None:
        thr = cfg["postprocess"].get("default_thr", {}).get(backend, 0.5)
    print(f"backend={backend} threshold={thr}")

    src = ImageSource(cfg["data"]["source"])
    names = src.list()[: cfg["data"].get("n_pages") or None]
    if a.max_pages:
        names = names[: a.max_pages]
    print(len(names), "pages")

    cache_file = os.path.join(out, "_cache.json")
    cache = json.load(open(cache_file, encoding="utf-8")) if os.path.exists(cache_file) else {}
    detector = build_detector(cfg["model"])

    t0, done = time.time(), 0
    for k, n in enumerate(names):
        if n in cache:
            continue
        try:
            img = src.read(n)
            cache[n] = {"error": "decode_failed", "dets": []} if img is None else detect_page(img, detector, cfg)
        except Exception as e:                      # одна плохая страница не должна ронять 5000
            cache[n] = {"error": f"{type(e).__name__}: {e}", "dets": []}
        done += 1
        if done % 100 == 0:
            print(f"  {k + 1}/{len(names)}  {(time.time() - t0) / done:.3f} s/page", flush=True)
            json.dump(cache, open(cache_file, "w", encoding="utf-8"))
    json.dump(cache, open(cache_file, "w", encoding="utf-8"))

    # --- итоговые файлы ---
    result, prefill, rows, n_err = {}, {}, [], 0
    for n in names:
        r = cache[n]
        tabs = [{"corners": dict(zip(("TL", "TR", "BR", "BL"), d["quad"])), "score": d["score"], **d["info"]}
                for d in r["dets"] if d["score"] >= thr]
        entry = {"has_table": bool(tabs), "tables": tabs}
        if "error" in r:
            entry["error"] = r["error"]; n_err += 1
        result[n] = entry
        prefill[n] = {"tables": [[d["quad"][i] for i in range(4)] for d in r["dets"] if d["score"] >= thr]}
        if tabs:
            rows.append((n, len(tabs), max(t["score"] for t in tabs)))
    json.dump(result, open(os.path.join(out, "tables_all.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(prefill, open(os.path.join(out, "labels_prefill.json"), "w", encoding="utf-8"), ensure_ascii=False)
    rows.sort(key=lambda r: -r[2])
    with open(os.path.join(out, "pages_with_tables.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["page", "n_tables", "max_score"]); w.writerows(rows)

    n_tables = sum(r[1] for r in rows)
    summary = {"tag": tag, "backend": backend, "threshold": thr, "n_pages": len(names), "n_errors": n_err,
               "pages_with_tables": len(rows), "tables_found": n_tables,
               "share_pages_with_tables": round(len(rows) / max(1, len(names)), 4),
               "mean_score": round(float(np.mean([t["score"] for e in result.values() for t in e["tables"]])), 4) if n_tables else None,
               "sec_per_page": round((time.time() - t0) / max(1, done), 4) if done else None,
               "env": env_info(), "config": cfg}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # --- картинки: страницы с найденными таблицами ---
    tiles = []
    for n, _, _ in rows[: a.max_vis]:
        img = src.read(n)
        keep = [(np.array(list(t["corners"].values()), np.float32), t["score"]) for t in result[n]["tables"]]
        vis = draw(img, [q for q, _ in keep], [s for _, s in keep])
        sx = cache[n].get("split_x")
        if sx is not None:
            cv2.line(vis, (int(sx), 0), (int(sx), vis.shape[0]), (255, 160, 0), max(2, vis.shape[1] // 600))
        cv2.imwrite(os.path.join(out, "vis_tables", os.path.splitext(os.path.basename(n))[0] + ".jpg"), vis)
        if len(tiles) < 6:
            tiles.append(cv2.resize(vis, (int(700 * vis.shape[1] / vis.shape[0]), 700)))
    if tiles:
        W = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        while len(tiles) % 3: tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(os.path.join(out, "montage_tables.jpg"), grid)

    print(f"\nГотово: {len(rows)} страниц с таблицами из {len(names)}, всего таблиц: {n_tables}, ошибок чтения: {n_err}")
    print("->", out)


if __name__ == "__main__":
    main()
