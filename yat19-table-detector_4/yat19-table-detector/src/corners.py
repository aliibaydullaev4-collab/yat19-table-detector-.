"""Работа с четырьмя угловыми точками таблицы."""
import numpy as np
import cv2


def order_corners(pts):
    """Порядок: Top-Left, Top-Right, Bottom-Right, Bottom-Left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = pts[:, 1] - pts[:, 0]
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return np.stack([tl, tr, br, bl]).astype(np.float32)


def box_to_quad(box):
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def quad_area(q):
    return float(cv2.contourArea(np.asarray(q, np.float32).reshape(-1, 1, 2)))


def quad_iou(a, b):
    a = cv2.convexHull(np.asarray(a, np.float32))
    b = cv2.convexHull(np.asarray(b, np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def refine_quad(gray, box, pad=0.03, max_angle=8.0):
    """Уточняет прямоугольник модели до четырёхугольника по линиям сетки внутри него.
    Если уточнение выглядит неправдоподобно — возвращает исходный прямоугольник."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    px, py = int(bw * pad), int(bh * pad)
    cx0, cy0 = max(0, int(x0) - px), max(0, int(y0) - py)
    cx1, cy1 = min(W, int(x1) + px), min(H, int(y1) + py)
    base = box_to_quad(box)
    crop = gray[cy0:cy1, cx0:cx1]
    if crop.size == 0 or min(crop.shape[:2]) < 40:
        return base
    blur = cv2.GaussianBlur(crop, (3, 3), 0)
    bw_img = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 10)
    kh = max(15, crop.shape[1] // 25)
    kv = max(15, crop.shape[0] // 25)
    hor = cv2.morphologyEx(bw_img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh, 1)))
    ver = cv2.morphologyEx(bw_img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv)))
    lines = cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return base
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    quad = order_corners(cv2.boxPoints(rect)) + np.array([cx0, cy0], np.float32)
    top = quad[1] - quad[0]
    angle = abs(np.degrees(np.arctan2(top[1], top[0])))
    ratio = quad_area(quad) / max(quad_area(base), 1.0)
    if angle > max_angle or not (0.6 <= ratio <= 1.3) or quad_iou(quad, base) < 0.6:
        return base
    return quad
