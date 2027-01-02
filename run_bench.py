import subprocess
import sys
import os
import itertools
from concurrent.futures import ThreadPoolExecutor

J = [
    (n, p, s)
    for s in range(20)
    for n in ("f1", "f2", "beam", "borehole", "piston", "cars", "servo")
    for p in (3, 6)
    if (n, p) != ("servo", 6)
]
J = [j for j in J if not os.path.exists("bench/%s_%d_%d.json" % j)]


def go(j):
    return subprocess.run(
        [sys.executable, "bench.py", j[0], str(j[1]), str(j[2]), str(j[2] + 1)],
        capture_output=True,
        text=True,
    )


with ThreadPoolExecutor(17) as e:
    for j, r in zip(J, e.map(go, J)):
        if r.returncode:
            print(j, r.stderr[-300:], flush=True)
print("done", len(os.listdir("bench")))
