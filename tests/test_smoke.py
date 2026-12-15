"""Сквозная проверка на синтетике: python tests/test_smoke.py  (или pytest)."""
import json, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def sh(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_pipeline_end_to_end():
    from src.synth import generate
    with tempfile.TemporaryDirectory() as d:
        z, ann, out = f"{d}/s.zip", f"{d}/g.json", f"{d}/res"
        generate(z, ann, n=150, seed=1)
        sh("src.prepare_data", "--source", z, "--out", out, "--check", "20")
        assert os.path.exists(f"{out}/splits.json")
        sh("src.run", "--source", z, "--annotations", ann, "--tag", "t", "--out", out)
        m = json.load(open(f"{out}/t/metrics.json", encoding="utf-8"))
        p = json.load(open(f"{out}/t/predictions.json", encoding="utf-8"))
        assert len(p) == m["stats"]["pages"] > 0
        assert m["test"]["page"]["accuracy"] >= 0.8, m["test"]


if __name__ == "__main__":
    test_pipeline_end_to_end(); print("smoke test OK")
