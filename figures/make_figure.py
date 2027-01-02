"""Figure 3: kernels as sets of matrices, drawn at the width of a column."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
INK, BLUE = "#222222", "#1f4f8f"
r = np.linspace(0, 1, 600)
fig, ax = plt.subplots(figsize=(3.25, 2.45))
ax.fill_between(r, np.maximum(2 * r * r - 1, 0), r**4, color="#f3c9b3", lw=0)
ax.fill_between(r, r**4, r * r, color="#cfdff0", lw=0)
ax.fill_between(r, r * r, 1, color="#93b4da", lw=0)
ax.plot(r, r, color=INK, lw=1.4, ls=(0, (4, 2)))
ax.plot(r, r * r, color=BLUE, lw=1)
ax.plot(r, r**4, color=BLUE, lw=1)
q = r[r >= 2**-0.5]
ax.plot(q, 2 * q * q - 1, color=INK, lw=1.4)
ax.plot(0.9, 0.65, "o", color="#b3261e", ms=4, zorder=6)
line = dict(arrowstyle="-", lw=0.7, shrinkB=1)
ax.text(0.05, 0.86, r"CR: $s\geq\rho^2$")
for text, xy, y in ((r"GD: $s=\rho$", (0.93, 0.93), 0.91), (r"$(0.9,\,0.65)$", (0.9, 0.65), 0.70),
                    (r"EHH: $s>\rho^4$", (0.72, 0.38), 0.49), ("HH only", (0.66, 0.05), 0.07),
                    (r"HH: $s\geq 2\rho^2-1$", (0.84, 2 * 0.84**2 - 1), 0.28)):
    ax.annotate(text, xy, xytext=(1.06, y), arrowprops=line, va="center")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"$\rho=R_{12}=R_{23}$", ylabel=r"$s=R_{13}$",
       xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig("slice.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("slice.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
