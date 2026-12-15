"""E4a の補足：H4b は「D<=1 の範囲」での動的偏差の加法性を問うが、本体の設計例（u_A を 8 へ）は
送り手 2 体以上で D>1 になる。許容内に収まる小さなステップ（u_A を 1 から 2、3 へ）で直接検定する。"""
import numpy as np
from common import save
from dprod.models import tier0
from dprod.protocols import Runner

out = {}
for eps in (0.002, 0.005):
    for target in (2.0, 3.0):
        rows = []
        for ns in (1, 2, 3, 4):
            R = Runner(tier0.pm1(eps, n_senders=ns), nt=1201)
            u0 = np.array([0.2] + [1.0] * ns); u = np.array([0.2] + [target] * ns)
            st = R.run_I(tuple(range(ns + 1)), u0, u0, receivers=(0,))[0]
            dy = R.run_I(tuple(range(ns + 1)), u, u0, receivers=(0,))[0]
            rows.append(dict(n=ns, D={l: x["d"] for l, x in dy["levels"].items()}, static={l: x["d"] for l, x in st["levels"].items()}))
        for r in rows:
            r["dyn_over_n_single"] = {l: (r["D"][l] - r["static"][l]) / (r["n"] * (rows[0]["D"][l] - rows[0]["static"][l])) for l in ("env", "cell", "pop")}
            r["total_over_n_single"] = {l: r["D"][l] / (r["n"] * rows[0]["D"][l]) for l in ("env", "cell", "pop")}
            print(eps, target, r["n"], {l: round(v, 3) for l, v in r["D"].items()}, {l: round(v, 3) for l, v in r["dyn_over_n_single"].items()})
        out[f"eps{eps}_to{target}"] = rows
save("additive_small", out, sub="E4")
