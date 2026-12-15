"""Рисунки для отчёта: схема пайплайна, примеры результатов, кривая F1(порог), эффект обрезки рамки."""
import json, os, sys
import numpy as np, cv2, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .data import ImageSource
from .preprocess import prepare, to_original
from .detectors import GridDetector
from .run import draw

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/figures"
os.makedirs(OUT, exist_ok=True)
cfg = yaml.safe_load(open("configs/exp1.yaml", encoding="utf-8"))
gold = json.load(open("data/synthetic_gold.json"))
splits = json.load(open("results/splits.json"))
src = ImageSource("data/synthetic_subset.zip")


def run_page(name, crop, thr):
    c = dict(cfg["preprocess"]); c["crop_border"] = crop
    img = src.read(name); p = prepare(img, c)
    ds = [d for d in GridDetector(cfg["model"]["grid"]).detect(p) if d.score >= thr]
    return draw(img, [to_original(d.quad, p) for d in ds], [d.score for d in ds])


def fit(img, w=420):
    return cv2.cvtColor(cv2.resize(img, (w, int(w * img.shape[0] / img.shape[1]))), cv2.COLOR_BGR2RGB)


# --- 1. схема пайплайна
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 2.6)
steps = ["ZIP-архив\n(5000 страниц)", "Разбиение\ntrain/val/test\n(по архивам)", "Предобработка:\nобрезка рамки,\nмасштаб, CLAHE",
         "Детектор\nGrid / TATR", "4 угла\n(TL,TR,BR,BL)", "Порог по val,\nJSON, метрики\nна test"]
for i, t in enumerate(steps):
    x = 0.1 + i * 1.8
    ax.add_patch(FancyBboxPatch((x, 0.6), 1.5, 1.4, boxstyle="round,pad=0.03", fc="#e8f0fe", ec="#3b5bdb"))
    ax.text(x + 0.75, 1.3, t, ha="center", va="center", fontsize=8.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 1.78, 1.3), xytext=(x + 1.53, 1.3), arrowprops=dict(arrowstyle="->", color="#333"))
plt.savefig(f"{OUT}/fig_pipeline.png", dpi=200, bbox_inches="tight"); plt.close()

# --- 2. примеры (по одному на тип страницы) из тестовой выборки
thr = json.load(open("results/grid_crop/metrics.json"))["threshold"]
by_kind = {}
for n in splits["test"]:
    by_kind.setdefault(gold[n]["kind"], []).append(n)
titles = {"table": "Страница с таблицей", "spine": "Тёмный корешок", "cover": "Обложка с рамкой", "underlined": "Подчёркнутый текст"}
tiles = [(titles[k], fit(run_page(by_kind[k][0], True, thr))) for k in titles if k in by_kind]
fig, axs = plt.subplots(1, len(tiles), figsize=(3.2 * len(tiles), 4.6))
for a, (t, im) in zip(np.atleast_1d(axs), tiles):
    a.imshow(im); a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_examples.png", dpi=170); plt.close()

# --- 3. влияние обрезки чёрной рамки: одна и та же страница без/с обрезкой
from .corners import quad_iou


def ok(name, crop):
    c = dict(cfg["preprocess"]); c["crop_border"] = crop
    img = src.read(name); p = prepare(img, c)
    ds = [d for d in GridDetector(cfg["model"]["grid"]).detect(p) if d.score >= thr]
    gts = [np.array(t, np.float32) for t in gold[name]["tables"]]
    pred = [to_original(d.quad, p) for d in ds]
    return len(pred) == len(gts) and all(max(quad_iou(q, g) for q in pred) >= .5 for g in gts)


pick = next((n for n in splits["test"] + splits["val"] + splits["train"]
             if gold[n]["tables"] and ok(n, True) and not ok(n, False)), splits["test"][0])
a, b = fit(run_page(pick, False, thr)), fit(run_page(pick, True, thr))
fig, axs = plt.subplots(1, 2, figsize=(7, 5))
for ax_, im, t in zip(axs, (a, b), ("Без обрезки рамки", "С обрезкой рамки")):
    ax_.imshow(im); ax_.set_title(t, fontsize=10); ax_.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_crop.png", dpi=170); plt.close()

# --- 4. F1(порог) на валидации
fig, ax = plt.subplots(figsize=(6, 3.4))
for tag, lab in (("grid_crop", "с обрезкой рамки"), ("grid_nocrop", "без обрезки")):
    m = json.load(open(f"results/{tag}/metrics.json"))
    ax.plot([r["thr"] for r in m["val_curve"]], [r["f1"] for r in m["val_curve"]], marker="o", ms=3, label=lab)
ax.set_xlabel("Порог score"); ax.set_ylabel("F1 на val (IoU ≥ 0.5)"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/fig_f1_thr.png", dpi=200); plt.close()
print("figures ->", OUT, "| crop-demo page:", pick)
