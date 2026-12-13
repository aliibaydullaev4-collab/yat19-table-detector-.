"""Проверка разрезания разворотов: синтетические развороты из двух страниц с тенью корешка."""
import os, sys
import numpy as np, cv2, yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.synth import make_page, PAPER_W
from src.preprocess import split_spread, prepare, to_original
from src.detectors import GridDetector
from src.corners import quad_iou


def make_spread(rng, border):
    a, ga = make_page("table", rng, False)
    b, gb = make_page(rng.choice(["table", "text"]), rng, False)
    sp = np.hstack([a, b]).astype(np.float32)
    x = PAPER_W                                              # тень корешка
    xs = np.arange(sp.shape[1])
    sp *= (1 - 0.55 * np.exp(-((xs - x) / 35.0) ** 2))[None, :, None]
    sp = np.clip(sp, 0, 255).astype(np.uint8)
    gts = list(ga) + [g + np.array([PAPER_W, 0], np.float32) for g in gb]
    if border:
        m = 60
        canvas = np.full((sp.shape[0] + 2 * m, sp.shape[1] + 2 * m, 3), 14, np.uint8)
        canvas[m:-m, m:-m] = sp
        sp, gts = canvas, [g + m for g in gts]
    return sp, gts


def run(split):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/exp1.yaml"), encoding="utf-8"))
    cfg["preprocess"]["split_spreads"] = split
    det, rng, ok, total, fp = GridDetector(cfg["model"]["grid"]), np.random.default_rng(5), 0, 0, 0
    for i in range(16):
        img, gts = make_spread(rng, border=i % 2 == 0)
        parts, sx = split_spread(img, cfg["preprocess"])
        sub_cfg = dict(cfg["preprocess"], crop_border=len(parts) == 1)
        preds = []
        for sub, (ox, oy), side in parts:
            p = prepare(sub, sub_cfg)
            preds += [(to_original(d.quad, p) + np.array([ox, oy], np.float32), d.score)
                      for d in det.detect(p) if d.score >= 0.5]
        for g in gts:
            total += 1; ok += any(quad_iou(q, g) >= 0.5 for q, _ in preds)
        fp += sum(all(quad_iou(q, g) < 0.5 for g in gts) for q, _ in preds)
    return ok, total, fp


def test_split_finds_all_tables():
    ok, total, fp = run(True)
    assert ok == total and fp == 0, (ok, total, fp)


if __name__ == "__main__":
    for s in (False, True):
        ok, total, fp = run(s)
        print(f"split_spreads={s}: найдено {ok}/{total} таблиц, лишних {fp}")
    test_split_finds_all_tables(); print("spread test OK")
