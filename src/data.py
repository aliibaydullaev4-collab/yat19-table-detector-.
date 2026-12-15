"""Загрузка данных: чтение изображений из ZIP/папки и разбиение train/val/test."""
import os
import re
import random
import zipfile
import numpy as np
import cv2

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


class ImageSource:
    """Единый доступ к изображениям, лежащим в ZIP-архиве или в обычной папке."""

    def __init__(self, path):
        self.path = path
        self.is_zip = os.path.isfile(path) and path.lower().endswith(".zip")
        self._zip = zipfile.ZipFile(path) if self.is_zip else None

    def list(self):
        if self.is_zip:
            names = [n for n in self._zip.namelist()
                     if n.lower().endswith(IMG_EXT) and "__MACOSX" not in n]
        else:
            names = []
            for root, _, files in os.walk(self.path):
                for f in files:
                    if f.lower().endswith(IMG_EXT):
                        names.append(os.path.relpath(os.path.join(root, f), self.path))
        return sorted(names)

    def read(self, name):
        """Возвращает BGR-изображение (uint8) или None, если файл повреждён."""
        if self.is_zip:
            buf = np.frombuffer(self._zip.read(name), np.uint8)
        else:
            buf = np.fromfile(os.path.join(self.path, name), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def default_group(name):
    """Ключ группировки: папка внутри архива либо префикс имени файла.
    Страницы одного дела/архива похожи, поэтому не должны попадать в разные выборки."""
    d = os.path.dirname(name)
    if d:
        return d
    stem = os.path.splitext(os.path.basename(name))[0]
    parts = stem.split("_")
    if len(parts) >= 6:                      # YAT-19: фонд_опись_дело_..._страница_id -> группа = дело
        return "_".join(parts[:-2])
    return re.sub(r"[_\-]?\d+$", "", stem) or stem


def make_splits(names, ratios, seed=42, group_fn=default_group):
    """Разбиение по группам (без утечки между выборками). Если групп мало —
    разбиение на уровне страниц."""
    groups = {}
    for n in names:
        groups.setdefault(group_fn(n), []).append(n)
    keys = sorted(groups)
    rng = random.Random(seed)
    if len(keys) < 10:
        items = list(names)
        rng.shuffle(items)
        units = [[i] for i in items]
    else:
        rng.shuffle(keys)
        units = [groups[k] for k in keys]
    total = len(names)
    targets = {k: ratios[k] * total for k in ("train", "val", "test")}
    out = {"train": [], "val": [], "test": []}
    for u in units:
        k = max(out, key=lambda s: targets[s] - len(out[s]))
        out[k].extend(u)
    return {k: sorted(v) for k, v in out.items()}
