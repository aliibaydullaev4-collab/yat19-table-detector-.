"""Предварительная обработка страницы: обрезка чёрной рамки сканера, масштаб, контраст."""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Prepared:
    image: np.ndarray      # BGR, обрезанное и уменьшенное изображение
    gray: np.ndarray       # полутоновое (без CLAHE)
    enh: np.ndarray        # полутоновое с CLAHE
    scale: float           # prepared = (original - offset) * scale
    offset: tuple          # (x0, y0) обрезки в координатах исходного изображения
    orig_shape: tuple      # (h, w) исходного изображения


def find_paper_box(img, max_side=800, max_frac=0.97):
    """Ищет светлую область листа внутри тёмной рамки. Возвращает (x0, y0, x1, y1)
    в координатах исходного изображения или всё изображение, если рамки нет."""
    h, w = img.shape[:2]
    full = (0, 0, w, h)
    k = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    t, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return full
    x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if bw * bh >= max_frac * g.shape[0] * g.shape[1]:
        return full
    inside = g[y:y + bh, x:x + bw]
    outside_mask = np.ones_like(g, bool)
    outside_mask[y:y + bh, x:x + bw] = False
    if outside_mask.sum() == 0 or inside.mean() < 1.5 * max(g[outside_mask].mean(), 1.0):
        return full          # снаружи нет заметно более тёмной рамки
    m = 0.005                # небольшой отступ внутрь листа
    x0 = int((x + m * g.shape[1]) / k); y0 = int((y + m * g.shape[0]) / k)
    x1 = int((x + bw - m * g.shape[1]) / k); y1 = int((y + bh - m * g.shape[0]) / k)
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def prepare(img, cfg):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = find_paper_box(img) if cfg.get("crop_border", True) else (0, 0, w, h)
    crop = img[y0:y1, x0:x1]
    scale = min(1.0, cfg.get("max_side", 1600) / max(crop.shape[:2]))
    if scale < 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enh = cv2.createCLAHE(2.0, (8, 8)).apply(gray) if cfg.get("clahe", True) else gray
    return Prepared(crop, gray, enh, scale, (x0, y0), (h, w))


def to_original(quad, prep):
    """Переносит координаты из обработанного изображения в исходное."""
    return np.asarray(quad, np.float32) / prep.scale + np.array(prep.offset, np.float32)


def split_spread(img, cfg):
    """Разворот (две страницы в кадре) -> [(часть, (x0, y0), 'left'|'right')]; иначе одна часть 'single'.
    Линия корешка ищется как самый тёмный сглаженный столбец в центральной полосе листа."""
    h, w = img.shape[:2]
    whole = [(img, (0, 0), "single")]
    if not cfg.get("split_spreads", True):
        return whole, None
    x0, y0, x1, y1 = find_paper_box(img) if cfg.get("crop_border", True) else (0, 0, w, h)
    bw, bh = x1 - x0, y1 - y0
    if bw < cfg.get("spread_min_aspect", 1.05) * bh:          # портретная страница
        return whole, None
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    prof = g.mean(axis=0)
    win = max(5, int(0.04 * bw)) | 1
    sm = cv2.blur(prof.reshape(1, -1), (win, 1)).ravel()
    lo, hi = int(0.40 * bw), int(0.60 * bw)
    band = sm[lo:hi]
    xs = lo + int(np.argmin(band))
    if np.median(band) - band.min() < 3.0:                     # корешок не выражен -> центр
        xs = bw // 2
    parts = [(img[y0:y1, x0:x0 + xs], (x0, y0), "left"),
             (img[y0:y1, x0 + xs:x1], (x0 + xs, y0), "right")]
    return parts, x0 + xs
