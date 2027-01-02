"""Coverage of the 95% predictive intervals, added after a second reading of the paper (the first analysis only had densities).
Same splits, starting points and models as bench.py. Tuned strengths are those already selected in bench/. Also stores the NLPD, to check that the fits are reproduced.
"""

import os
import sys
import json
import bench as B
import numpy as np
import torch


def sc(F, X, c, Xt, ct, yt):
    p = X.shape[1]
    t = F["t"]
    K = F["R"][ct][:, c] * torch.exp(
        -(((Xt[:, None] - X[None]) ** 2) / (2 * torch.exp(2 * t[:p]))).sum(-1)
    )
    m = F["mu"] + K @ F["a"]
    w = torch.linalg.solve_triangular(F["C"], K.T, upper=False)
    v = F["s2"] * (1 + torch.exp(t[p]) - (w**2).sum(0)).clamp_min(1e-10)
    z = (yt - m) / torch.sqrt(v)
    return [
        float((z.abs() < 1.959964).double().mean()),
        float((0.5 * torch.log(2 * np.pi * v) + z**2 / 2).mean()),
        float(torch.exp(t[p])),
        float(torch.linalg.eigvalsh(F["R"])[0]),
    ]


def one(name, per, s):
    X, c, y, Xt, ct, yt, L = B.data(name, per, s)
    old = json.load(open(f"bench/{name}_{per}_{s}.json"))
    out = {}
    S = lambda F: sc(F, X, c, Xt, ct, yt)
    out["I"] = S(B.fit(X, c, y, L, "fixed", None, R0=torch.eye(L)))
    for k in ("CR", "CRs", "F2", "HH"):
        for pen, g in (("ml", 0), ("eta", 2), ("eta", "sel"), ("ridge", 2), ("ridge", "sel")):
            if pen == "ridge" and k == "CR":
                continue
            v = old[f"{k}|{pen}|sel"][2] if g == "sel" else g
            out[f"{k}|{pen}|{g}"] = S(
                B.fit(
                    X,
                    c,
                    y,
                    L,
                    k,
                    np.random.default_rng([s, 7]),
                    eta=v if pen == "eta" else 1,
                    lam=v if pen == "ridge" else 0,
                )
            ) + [old[f"{k}|{pen}|{g}"][1]]
    json.dump(out, open(f"coverage/{name}_{per}_{s}.json", "w"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        J = [f[:-5].split("_") for f in sorted(os.listdir("bench")) if f.endswith(".json")]
        J = [j for j in J if not os.path.exists("coverage/%s_%s_%s.json" % tuple(j))]
        J.sort(key=lambda j: int(j[2]))
        with ThreadPoolExecutor(14) as e:
            for j, r in zip(
                J,
                e.map(
                    lambda j: subprocess.run(
                        [sys.executable, "coverage.py", *j], capture_output=True, text=True
                    ),
                    J,
                ),
            ):
                if r.returncode:
                    print(j, r.stderr[-300:], flush=True)
        print("done", len(os.listdir("coverage")))
