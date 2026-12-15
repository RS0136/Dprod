"""実験スクリプト共通：並列実行、JSON 出力。"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
NJOBS = int(os.environ.get("DPROD_NJOBS", "18"))


class Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        return super().default(o)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if np.isnan(f):
            return None
        if np.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (set, frozenset)):
        return sorted(_clean(list(o)))
    return o


def save(name, obj, sub=None):
    d = os.path.join(ROOT, "results", sub or name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "summary.json" if sub is None else name + ".json")
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=1, ensure_ascii=False)
    return path


def pmap(fun, items, njobs=None, batch="auto"):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=njobs or NJOBS, batch_size=batch)(delayed(fun)(*it) if isinstance(it, tuple) else delayed(fun)(it) for it in items)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return round(time.time() - self.t0, 1)
