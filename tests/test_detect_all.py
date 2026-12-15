"""Тест обработки всего ZIP: синтетические страницы с таблицей и без -> tables_all.json с 4 углами."""
import json, os, subprocess, sys, tempfile, zipfile
import numpy as np, cv2


def make_page(with_table, seed):
    rng = np.random.default_rng(seed)
    img = np.full((1400, 1000, 3), 235, np.uint8)
    for y in range(120, 1300, 40):                      # «текст»
        cv2.line(img, (100, y), (100 + int(rng.integers(300, 800)), y), (60, 60, 60), 3)
    if with_table:
        img[:] = 235
        x0, y0, x1, y1 = 150, 300, 850, 900
        for i in range(7):
            y = y0 + (y1 - y0) * i // 6; cv2.line(img, (x0, y), (x1, y), (30, 30, 30), 3)
        for j in range(5):
            x = x0 + (x1 - x0) * j // 4; cv2.line(img, (x, y0), (x, y1), (30, 30, 30), 3)
    return img


def test_all_pages():
    with tempfile.TemporaryDirectory() as d:
        zp = os.path.join(d, "pages.zip")
        with zipfile.ZipFile(zp, "w") as z:
            for i in range(10):
                ok, buf = cv2.imencode(".jpg", make_page(i % 2 == 0, i))
                z.writestr(f"case{i // 3}/page_{i:03d}.jpg", buf.tobytes())
        r = subprocess.run([sys.executable, "-m", "src.detect_all", "--source", zp, "--backend", "grid",
                            "--tag", "t_all", "--out", d, "--thr", "0.5"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        res = json.load(open(os.path.join(d, "t_all", "tables_all.json"), encoding="utf-8"))
        assert len(res) == 10
        with_t = [n for n, v in res.items() if v["has_table"]]
        assert len(with_t) == 5, with_t                  # страницы 0,2,4,6,8
        c = res[with_t[0]]["tables"][0]["corners"]
        assert set(c) == {"TL", "TR", "BR", "BL"}
        assert abs(c["TL"][0] - 150) < 30 and abs(c["BR"][1] - 900) < 30
    print("OK")


if __name__ == "__main__":
    test_all_pages()
