"""Подготовка данных: проверка архива, статистика изображений, разбиение train/val/test.

  python -m src.prepare_data --source data/yat19_subset.zip --out results
Создаёт results/dataset_stats.json и results/splits.json (его потом использует src.run).
"""
import argparse, json, os
import numpy as np
import yaml
from .data import ImageSource, make_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1.yaml")
    ap.add_argument("--source"); ap.add_argument("--out", default="results")
    ap.add_argument("--check", type=int, default=300, help="сколько страниц декодировать для статистики (0 = все)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    src = ImageSource(a.source or cfg["data"]["source"])
    names = src.list()[: cfg["data"].get("n_pages") or None]
    os.makedirs(a.out, exist_ok=True)

    rng = np.random.default_rng(cfg["seed"])
    sample = names if a.check == 0 else list(rng.choice(names, min(a.check, len(names)), replace=False))
    shapes, bad = [], []
    for n in sample:
        img = src.read(n)
        if img is None:
            bad.append(n)
        else:
            shapes.append(img.shape[:2])
    hs, ws = (np.array([s[0] for s in shapes]), np.array([s[1] for s in shapes])) if shapes else (np.array([0]), np.array([0]))
    stats = {"n_images": len(names), "checked": len(sample), "corrupt": bad,
             "height": {"min": int(hs.min()), "median": int(np.median(hs)), "max": int(hs.max())},
             "width": {"min": int(ws.min()), "median": int(np.median(ws)), "max": int(ws.max())}}
    json.dump(stats, open(os.path.join(a.out, "dataset_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    split_file = os.path.join(a.out, "splits.json")
    splits = make_splits(names, cfg["data"]["split"], cfg["seed"])
    json.dump(splits, open(split_file, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"images={len(names)} corrupt(in sample)={len(bad)} "
          f"size(median)={int(np.median(ws))}x{int(np.median(hs))}")
    print({k: len(v) for k, v in splits.items()}, "->", split_file)


if __name__ == "__main__":
    main()
