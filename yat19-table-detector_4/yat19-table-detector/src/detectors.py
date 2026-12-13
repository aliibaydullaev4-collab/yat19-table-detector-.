"""Детекторы таблиц: классический Grid Detection (бейзлайн) и Table Transformer (TATR)."""
from dataclasses import dataclass
import numpy as np
import cv2
from .corners import order_corners, box_to_quad, refine_quad


@dataclass
class Detection:
    quad: np.ndarray   # 4x2: TL, TR, BR, BL (в координатах обработанного изображения)
    score: float
    info: dict


def _count_clusters(vals, tol):
    if len(vals) == 0:
        return 0
    vals = np.sort(np.asarray(vals))
    return 1 + int(np.sum(np.diff(vals) > tol))


class GridDetector:
    """Поиск прямоугольной сетки: бинаризация -> длинные линии -> пересечения -> контуры -> фильтры."""

    def __init__(self, cfg):
        self.line_div = cfg.get("line_div", 40)
        self.min_area = cfg.get("min_area_frac", 0.02)
        self.max_area = cfg.get("max_area_frac", 0.90)
        self.min_lines = cfg.get("min_lines", 3)

    def detect(self, prep, floor=0.05):
        g = prep.gray
        H, W = g.shape
        blur = cv2.GaussianBlur(g, (3, 3), 0)
        bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 10)
        kl_h = max(20, W // self.line_div)
        kl_v = max(20, H // self.line_div)
        hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kl_h, 1)))
        ver = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kl_v)))
        hor = cv2.dilate(hor, np.ones((3, 3), np.uint8))
        ver = cv2.dilate(ver, np.ones((3, 3), np.uint8))
        joints = cv2.bitwise_and(hor, ver)                     # ключевой шаг: пересечения линий
        n, _, _, cent = cv2.connectedComponentsWithStats(joints)
        cent = cent[1:]                                         # без фона
        lines = cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tol = max(8.0, 0.006 * max(H, W))
        out = []
        for c in cnts:
            rect = cv2.minAreaRect(c)
            (rw, rh) = rect[1]
            if rw < 1 or rh < 1:
                continue
            area_frac = rw * rh / float(H * W)
            if not (self.min_area <= area_frac <= self.max_area):
                continue                                        # мелочь / рамка всей страницы
            if min(rw, rh) / max(rw, rh) < 0.12:
                continue                                        # корешок, подчёркивание
            quad = order_corners(cv2.boxPoints(rect))
            poly = quad.reshape(-1, 1, 2)
            inside = np.array([p for p in cent
                               if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True) >= -tol]) \
                if len(cent) else np.zeros((0, 2))
            if len(inside) < 4:
                continue
            n_cols = _count_clusters(inside[:, 0], tol)
            n_rows = _count_clusters(inside[:, 1], tol)
            if n_cols < self.min_lines or n_rows < self.min_lines:
                continue                                        # пустая декоративная рамка
            n_cells = (n_cols - 1) * (n_rows - 1)
            completeness = min(1.0, len(inside) / float(n_cols * n_rows))
            score = min(1.0, n_cells / 12.0) * min(1.0, completeness / 0.7)
            if score >= floor:
                out.append(Detection(quad, float(score),
                                     {"rows": n_rows - 1, "cols": n_cols - 1,
                                      "joints": int(len(inside))}))
        return sorted(out, key=lambda d: -d.score)


class TATRDetector:
    """Table Transformer (DETR) microsoft/table-transformer-detection, предобученный на PubTables-1M."""

    def __init__(self, cfg):
        import torch
        from PIL import Image  # noqa: F401
        from transformers import AutoImageProcessor, TableTransformerForObjectDetection
        self.torch = torch
        self.device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = cfg.get("checkpoint", "microsoft/table-transformer-detection")
        self.processor = AutoImageProcessor.from_pretrained(ckpt)
        self.model = TableTransformerForObjectDetection.from_pretrained(ckpt).to(self.device).eval()
        self.refine = cfg.get("refine_quad", True)

    def detect(self, prep, floor=0.05):
        from PIL import Image
        rgb = cv2.cvtColor(prep.image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs, threshold=floor, target_sizes=[(h, w)])[0]
        dets = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            name = self.model.config.id2label[int(label)]
            if name not in ("table", "table rotated"):
                continue
            box = [float(v) for v in box.tolist()]
            quad = refine_quad(prep.enh, box) if self.refine else box_to_quad(box)
            dets.append(Detection(order_corners(quad), float(score), {"class": name}))
        return sorted(dets, key=lambda d: -d.score)


def build_detector(model_cfg):
    b = model_cfg["backend"]
    if b == "grid":
        return GridDetector(model_cfg.get("grid", {}))
    if b == "tatr":
        return TATRDetector(model_cfg.get("tatr", {}))
    raise ValueError(f"unknown backend: {b}")
