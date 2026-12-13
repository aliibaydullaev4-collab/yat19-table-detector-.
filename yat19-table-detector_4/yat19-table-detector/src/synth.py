"""Синтетические страницы для проверки работоспособности пайплайна (smoke-test).
ВАЖНО: это не YAT-19. Данные нужны только чтобы убедиться, что цепочка
«ZIP -> предобработка -> детектор -> 4 угла -> метрики» работает и воспроизводится."""
import io
import json
import os
import zipfile
import numpy as np
import cv2

PAPER_W, PAPER_H = 1240, 1754


def _scribble(img, x, y, w, rng, color=70):
    """Имитация рукописной строки: цепочка небольших дуг."""
    cx = x
    while cx < x + w:
        L = int(rng.integers(8, 28))
        pts = [(cx + i, y + int(4 * np.sin(i / 3.0 + rng.random() * 6)) + int(rng.integers(-2, 3)))
               for i in range(0, L, 2)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
        cx += L + int(rng.integers(3, 10))


def _text_block(img, rng, x0, y0, x1, y1, step=40):
    for y in range(y0, y1, step):
        w = int((x1 - x0) * rng.uniform(0.5, 1.0))
        _scribble(img, x0, y, w, rng)


def _draw_table(img, rng, existing=()):
    cols, rows = int(rng.integers(3, 9)), int(rng.integers(4, 15))
    w = int(rng.uniform(0.55, 0.88) * PAPER_W)
    cell_h = int(rng.integers(38, 70))
    h = min(rows * cell_h, int(0.8 * PAPER_H))
    rows = max(3, h // cell_h)
    h = rows * cell_h
    x0 = int(rng.integers(60, PAPER_W - w - 60))
    for _ in range(12):                       # подбираем место с зазором >= 70 px до других таблиц
        y0 = int(rng.integers(120, PAPER_H - h - 120))
        if all(y0 + h + 70 < g[0][1] or y0 > g[2][1] + 70 for g in existing):
            break
    else:
        return None                           # места нет — вторую таблицу не рисуем
    xs = np.cumsum(np.r_[0, rng.uniform(0.6, 1.6, cols)]); xs = (xs / xs[-1] * w).astype(int) + x0
    ys = np.linspace(y0, y0 + h, rows + 1).astype(int)
    th = int(rng.integers(2, 4)); col = int(rng.integers(40, 110))
    for x in xs:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), col, th, cv2.LINE_AA)
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), col, th, cv2.LINE_AA)
    for r in range(rows):
        for c in range(cols):
            if rng.random() < 0.6:
                _scribble(img, xs[c] + 6, ys[r] + cell_h // 2, max(10, int((xs[c + 1] - xs[c]) * rng.uniform(0.3, 0.8))), rng)
    return np.array([[xs[0], ys[0]], [xs[-1], ys[0]], [xs[-1], ys[-1]], [xs[0], ys[-1]]], np.float32)


def make_page(kind, rng, border):
    paper = np.full((PAPER_H, PAPER_W), 205, np.uint8)
    grad = np.linspace(0, 1, PAPER_W)[None, :]
    paper = np.clip(paper - 25 * grad ** 2, 0, 255).astype(np.uint8)
    paper = np.clip(paper.astype(np.int16) + rng.normal(0, 5, paper.shape), 0, 255).astype(np.uint8)
    gts = []
    if kind == "table":
        for _ in range(1 if rng.random() < 0.75 else 2):
            q = _draw_table(paper, rng, gts)
            if q is not None:
                gts.append(q)
        if rng.random() < 0.5:
            _text_block(paper, rng, 80, 60, PAPER_W - 80, 110)
    elif kind == "text":
        _text_block(paper, rng, 100, 120, PAPER_W - 100, PAPER_H - 150)
    elif kind == "underlined":                       # подчёркивания: линии без вертикалей
        for y in range(160, PAPER_H - 150, 70):
            _scribble(paper, 100, y, PAPER_W - 220, rng)
            cv2.line(paper, (100, y + 12), (PAPER_W - 120, y + 12), 90, 2, cv2.LINE_AA)
    elif kind == "cover":                            # обложка с двойной рамкой
        cv2.rectangle(paper, (70, 70), (PAPER_W - 70, PAPER_H - 70), 50, 5)
        cv2.rectangle(paper, (100, 100), (PAPER_W - 100, PAPER_H - 100), 70, 2)
        _text_block(paper, rng, 300, 600, PAPER_W - 300, 900, 60)
    elif kind == "spine":                            # тёмный корешок
        x = int(rng.choice([int(0.03 * PAPER_W), PAPER_W // 2]))
        cv2.rectangle(paper, (x, 0), (x + int(rng.integers(18, 40)), PAPER_H), 45, -1)
        _text_block(paper, rng, 120, 150, PAPER_W - 100, PAPER_H - 200)
    # небольшой поворот страницы
    ang = rng.uniform(-1.5, 1.5)
    M = cv2.getRotationMatrix2D((PAPER_W / 2, PAPER_H / 2), ang, 1.0)
    paper = cv2.warpAffine(paper, M, (PAPER_W, PAPER_H), borderMode=cv2.BORDER_REPLICATE)
    gts = [cv2.transform(q.reshape(-1, 1, 2), M).reshape(4, 2) for q in gts]
    if border:                                       # чёрная рамка сканера
        mx, my = int(rng.integers(40, 90)), int(rng.integers(40, 90))
        canvas = np.clip(rng.normal(14, 4, (PAPER_H + 2 * my, PAPER_W + 2 * mx)), 0, 60).astype(np.uint8)
        canvas[my:my + PAPER_H, mx:mx + PAPER_W] = paper
        gts = [g + np.array([mx, my], np.float32) for g in gts]
        paper = canvas
    return cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR), gts


KINDS = ["table", "text", "underlined", "cover", "spine"]
WEIGHTS = [0.40, 0.20, 0.12, 0.14, 0.14]


def generate(zip_path, ann_path, n=300, seed=0, n_archives=24):
    rng = np.random.default_rng(seed)
    ann = {}
    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for i in range(n):
            kind = rng.choice(KINDS, p=WEIGHTS)
            img, gts = make_page(kind, rng, border=rng.random() < 0.5)
            name = f"arch{i % n_archives:02d}_{i:04d}.jpg"
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            z.writestr(name, buf.tobytes())
            ann[name] = {"kind": str(kind), "tables": [g.round(1).tolist() for g in gts]}
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(ann, f, ensure_ascii=False)
    return ann


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", default="data/synthetic_subset.zip")
    ap.add_argument("--ann", default="data/synthetic_gold.json")
    a = ap.parse_args()
    ann = generate(a.zip, a.ann, a.n, a.seed)
    print(f"{len(ann)} synthetic pages ->", a.zip)
