import json
import urllib.request
import time
import os
import sys
from concurrent.futures import ThreadPoolExecutor

O = json.load(open("frame.json"))


def g(i):
    f = f"pdfs/{i:03d}.pdf"
    for k in range(3):
        if os.path.exists(f):
            return
        try:
            b = urllib.request.urlopen(
                urllib.request.Request(
                    "https://arxiv.org/pdf/" + O[i - 1]["id"],
                    headers={"User-Agent": "python-urllib"},
                ),
                timeout=50,
            ).read()
            assert b[:4] == b"%PDF"
            open(f, "wb").write(b)
        except Exception as e:
            err = e
            time.sleep(3)
    if not os.path.exists(f):
        print(i, err)


with ThreadPoolExecutor(3) as e:
    list(e.map(g, map(int, sys.argv[1:])))
