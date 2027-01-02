import fitz
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")


def pages(i):
    return [
        re.sub(r"\s+", " ", p.get_text().replace("-\n", ""))
        for p in fitz.open(f"pdfs/{int(i):03d}.pdf")
    ]


def show(i, pat, n, w):
    P = pages(i)
    last = (-1, -999)
    k = 0
    for a, p in enumerate(P):
        for m in re.finditer(pat, p, re.I):
            if a == last[0] and m.start() - last[1] < w:
                continue
            last = (a, m.start())
            print(f"  [p{a+1}] …{p[max(0,m.start()-w//2):m.start()+w//2]}")
            k += 1
            if k >= n:
                return


if __name__ == "__main__":
    pat, n, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for i in sys.argv[4:]:
        print("\n###", i, len(pages(i)), "p")
        show(i, pat, n, w)
