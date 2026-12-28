#!/usr/bin/env python3.10
# -*- coding: utf-8 -*-
"""data-prep: environment + network probe, plus notebook dump. Writes log, prints short summary."""
import json
import os
import subprocess
import sys

LOG = "/home/mdmeng/safa-rec/logs/dp_probe.log"
NB = "/home/mdmeng/safa-rec/ReChorus/data/MovieLens_1M/MovieLens-1M.ipynb"
NBDUMP = "/home/mdmeng/safa-rec/logs/dp_notebook.py"
BASE = "/home/mdmeng/safa-rec"

out = []


def w(s):
    out.append(str(s))


w("python=%s" % sys.version.replace("\n", " "))
for m in ("pandas", "numpy", "requests", "tqdm"):
    try:
        mod = __import__(m)
        w("pkg %s=%s" % (m, getattr(mod, "__version__", "?")))
    except Exception as e:
        w("pkg %s MISSING %s" % (m, type(e).__name__))

w("--- disk ---")
st = os.statvfs(BASE)
w("free_gb=%.1f" % (st.f_bavail * st.f_frsize / 1e9))

w("--- grocery dir ---")
g = os.path.join(BASE, "ReChorus/data/Grocery_and_Gourmet_Food")
if os.path.isdir(g):
    for f in sorted(os.listdir(g)):
        p = os.path.join(g, f)
        w("%s %s" % (f, os.path.getsize(p) if os.path.isfile(p) else "DIR"))
    for f in ("train.csv", "dev.csv", "test.csv"):
        p = os.path.join(g, f)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                head = [next(fh).rstrip("\n") for _ in range(2)]
            w("HEAD %s: %r" % (f, head))
else:
    w("no grocery dir")

w("--- ml1m dir ---")
d = os.path.join(BASE, "ReChorus/data/MovieLens_1M")
for f in sorted(os.listdir(d)):
    w("%s %s" % (f, os.path.getsize(os.path.join(d, f))))

w("--- notebook code cells ---")
try:
    nb = json.load(open(NB, encoding="utf-8"))
    cells = []
    for c in nb.get("cells", []):
        src = "".join(c.get("source", []))
        cells.append("# %% [%s]\n%s" % (c.get("cell_type"), src))
    txt = "\n\n".join(cells)
    open(NBDUMP, "w", encoding="utf-8").write(txt)
    w("dumped %d cells, %d chars -> %s" % (len(cells), len(txt), NBDUMP))
except Exception as e:
    w("notebook dump failed: %r" % (e,))

w("--- network probes ---")
URLS = [
    ("grouplens-http", "http://files.grouplens.org/datasets/movielens/ml-1m.zip"),
    ("grouplens-https", "https://files.grouplens.org/datasets/movielens/ml-1m.zip"),
    ("grouplens-page", "https://grouplens.org/datasets/movielens/"),
    ("hf-mirror-api-movielens", "https://hf-mirror.com/api/datasets?search=movielens+1m"),
    ("hf-mirror-ml1m-zip", "https://hf-mirror.com/datasets/recsys-dev/MovieLens-1M/resolve/main/ml-1m.zip"),
    ("modelscope-ml1m", "https://www.modelscope.cn/datasets/datasets/movielens-1m"),
    ("gh-proxy-root", "https://gh-proxy.com/"),
    ("snap-stanford", "https://snap.stanford.edu/data/"),
    ("aliyun-pypi", "https://mirrors.aliyun.com/pypi/simple/pandas/"),
]
for name, url in URLS:
    try:
        r = subprocess.run(["curl", "-sS", "-o", "/dev/null", "-w",
                            "code:%{http_code},bytes:%{size_download},secs:%{time_total}",
                            "--max-time", "25", "-L", "-r", "0-2000", url],
                           capture_output=True, text=True, timeout=40)
        w("%-24s %s | rc=%s %s" % (name, r.stdout.strip(), r.returncode,
                                   r.stderr.strip()[:120]))
    except Exception as e:
        w("%-24s EXC %r" % (name, e))

os.makedirs(os.path.dirname(LOG), exist_ok=True)
open(LOG, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("LOG=%s lines=%d" % (LOG, len(out)))
