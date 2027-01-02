import subprocess
import sys
import os
from concurrent.futures import ThreadPoolExecutor

J = [
    (m, n, p, s)
    for s in range(10)
    for m in "AB"
    for n in ("f1", "f2", "beam", "borehole", "piston", "cars", "servo")
    for p in (3, 6)
    if (n, p) != ("servo", 6)
]
J = [j for j in J if not os.path.exists("robust/%s_%s_%d_%d.json" % j)]


def go(j):
    return subprocess.run(
        [sys.executable, "robust.py", *map(str, j)], capture_output=True, text=True
    )


with ThreadPoolExecutor(16) as e:
    for j, r in zip(J, e.map(go, J)):
        if r.returncode:
            print(j, r.stderr[-300:], flush=True)
print("done", len(os.listdir("robust")))
