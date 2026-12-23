"""The two figures of the paper.

Figure 1 (Spending_News_Profiles.pdf): estimated annual responses of
purchases to military news, each divided by its own peak, read from the
saved output empirical.json of the replication package.
Figure 2 (persistence.pdf): share of the loss under bills that a payment at
year 29 recovers, for geometric spending profiles a_t = rho^t, from the
closed formula of Theorem 1.

Usage: python plot_figures.py path/to/empirical.json output_folder
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

BETA, G0, DEBT, NU = 0.97, 0.20, 0.60, 1.0
BLACK, GREY = "#000000", "#808080"


def reference():
    lo, hi = G0 + 0.3, 1.0
    f = lambda n: (n - G0) * (1 - n ** (1 + NU)) / ((1 - BETA) * n) - DEBT
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    n = 0.5 * (lo + hi)
    c = n - G0
    H = (1 - n ** (1 + NU)) / (1 - BETA)
    return n, c, H, n / (n + NU * c), (1 + NU) * c * n ** NU


def share(rho, j=29):
    n, c, H, ng, z = reference()
    kr, kv = 2 * z * ng, 2 * H * (1 - ng)
    A = lambda i: kr / (1 - BETA * rho) + kv * rho ** i
    T = lambda i: z * z / (1 - BETA) - 2 * z * H + H * H / BETA ** i
    return 1 - (T(0) / T(j)) * (A(j) / A(0)) ** 2


def profiles(src, out):
    rows = json.load(open(src))["rows"]
    full, post = rows[0], rows[1]
    fig, ax = plt.subplots(figsize=(5.9, 2.7), layout="constrained")
    for row, label, col, mark, line in ((full, "Full sample", BLACK, "o", "-"),
                                        (post, "Sample from 1947", GREY, "s", ":")):
        a = np.array(row["annual"])
        p = row["peak"]
        x = np.arange(len(a))
        ax.plot(x, a / a[p], marker=mark, ls=line, ms=3.5, color=col, label=label)
        if row is full:
            ax.plot(x[p:], row["rho"] ** (x[p:] - p), "--", lw=1.5, color=col, label="Full sample: fitted decline")
    ax.axhline(0, color="#777777", lw=0.6)
    ax.set(xlabel="Years after the news (year 0 is the year of the news)", ylabel="Response / own peak",
           xticks=range(10))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(out, metadata={"CreationDate": None})


def persistence(out):
    rho = np.linspace(0, 1, 401)
    y = 100 * np.array([share(r) for r in rho])
    fig, ax = plt.subplots(figsize=(5.4, 2.7), layout="constrained")
    ax.plot(rho, y, color=BLACK, lw=2)
    ax.plot([0, 1], [y[0], y[-1]], "o", color=BLACK, ms=5)
    ax.annotate(f"{y[0]:.1f} percent: one-year pulse", (0, y[0]), xytext=(0.05, y[0] + 0.5), fontsize=8)
    ax.annotate(f"{y[-1]:.1f} percent: permanent news", (1, y[-1]), xytext=(0.52, y[-1] + 1.5), fontsize=8)
    ax.set(xlabel="Annual persistence of spending news", ylabel="Share recovered (percent)",
           xlim=(-0.02, 1.02), ylim=(0, 54))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.savefig(out, metadata={"CreationDate": None})


if __name__ == "__main__":
    src, folder = sys.argv[1], sys.argv[2]
    profiles(src, os.path.join(folder, "Spending_News_Profiles.pdf"))
    persistence(os.path.join(folder, "persistence.pdf"))
