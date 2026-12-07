"""Independent checks for "Ordinary debt offers little insurance against
persistent fiscal news".

This program does not import any program of the replication package. It
recomputes, from the definitions in the paper,

  A. the reference economy and the constants of Theorem 1;
  B. every number in the paper that comes from the local formula;
  C. exact optima of the nonlinear planning problems (indexed debt, bills,
     one later zero, a two-date book with a fixed face ratio) in 50-digit
     arithmetic, and their comparison with the local formula;
  D. the reversal proposition: threshold values and exact spanning;
  E. the financing set: corner enumeration and a random search;
  F. the local projections from the Ramey-Zubairy data file (needs
     rzdatnew.csv; skipped with a notice if the file is absent);
  G. the two war episodes (same data file) and the defence share series.

Usage:  python independent_checks.py [folder with rzdatnew.csv and
        BEA_Defense_Share.csv]

Every check prints PASS or FAIL; the last line is ALL PASSED or the number
of failures. Standard library, numpy and mpmath only.
"""
import csv
import json
import itertools
import math
import os
import sys

import numpy as np
from mpmath import mp, mpf, sqrt as msqrt, log as mlog, findroot, matrix

mp.dps = 50
FAILS = []
COUNT = [0]


def check(name, ok, detail=""):
    COUNT[0] += 1
    tag = "PASS" if ok else "FAIL"
    if not ok:
        FAILS.append(name)
    print(f"[{tag}] {name}" + (f"   ({detail})" if detail else ""))


def close(x, y, tol):
    return abs(float(x) - float(y)) <= tol


# ---------------------------------------------------------------- A
BETA, G0, DEBT = 0.97, 0.20, 0.60


def reference(nu=1.0, beta=BETA, g=G0, debt=DEBT):
    """Steady labour from debt/output = (n-g)(1-n^(1+nu))/((1-beta) n)."""
    lo, hi = g + 0.3, 1.0
    f = lambda n: (n - g) * (1 - n ** (1 + nu)) / ((1 - beta) * n) - debt
    assert f(lo) > 0 > f(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    n = 0.5 * (lo + hi)
    c = n - g
    H = (1 - n ** (1 + nu)) / (1 - beta)
    ng = n / (n + nu * c)
    z = (1 + nu) * c * n ** nu
    k0 = 1 / (c * n ** nu)
    h = c ** -2 + k0 * nu * n ** (nu - 1)
    return dict(n=n, c=c, H=H, ng=ng, z=z, k0=k0, h=h, nu=nu, beta=beta)


R = reference()
print("A. Reference economy")
check("steady labour .988653", close(R["n"], 0.988653, 5e-7), f"{R['n']:.7f}")
check("debt value cH is .60 of output", close(R["c"] * R["H"] / R["n"], 0.60, 1e-12))
check("z = 1.5594, n_g = .5563, h = 2.8903",
      close(R["z"], 1.5594, 5e-5) and close(R["ng"], 0.5563, 5e-5) and close(R["h"], 2.8903, 5e-5),
      f"z={R['z']:.5f} ng={R['ng']:.5f} h={R['h']:.5f}")
check("consumption share c/Y = .798", close(R["c"] / R["n"], 0.798, 5e-4), f"{R['c']/R['n']:.4f}")


# ---------------------------------------------------------------- B
def A_T(a, p, ref=R):
    """A(p) and T(p) of the paper; a = profile (list; zero afterwards),
    p = shares by payment date."""
    b = ref["beta"]
    S = sum(b ** t * x for t, x in enumerate(a))
    A = 2 * ref["z"] * ref["ng"] * S + 2 * ref["H"] * (1 - ref["ng"]) * sum(
        q * (a[j] if j < len(a) else 0.0) for j, q in enumerate(p))
    T = ref["z"] ** 2 / (1 - b) - 2 * ref["z"] * ref["H"] + ref["H"] ** 2 * sum(
        q * q / b ** j for j, q in enumerate(p))
    return A, T


def unit(j):
    return [0.0] * j + [1.0]


def coef(a, p, ref=R):
    A, T = A_T(a, p, ref)
    return ref["h"] * A * A / (8 * T)


def logbp(a, p, ref=R, point=1.0):
    """Leading-order loss in log basis points for a peak of `point`
    percentage points of steady output."""
    delta = 0.01 * point * ref["n"]
    return 1e4 * (1 - ref["beta"]) * coef(a, p, ref) * delta ** 2


def recovery(a, p, ref=R):
    return 1 - coef(a, p, ref) / coef(a, unit(0), ref)


def best_pure(a, last=29, ref=R):
    """Best pure payment date 0..last; zero loss if A changes sign."""
    As = [A_T(a, unit(j), ref)[0] for j in range(last + 1)]
    if min(As) < 0 < max(As):
        return None, 0.0
    vals = [coef(a, unit(j), ref) for j in range(last + 1)]
    j = int(np.argmin(vals))
    return j, vals[j]


def summary(a, last=29, ref=R):
    bill = logbp(a, unit(0), ref)
    j, v = best_pure(a, last, ref)
    best = 1e4 * (1 - ref["beta"]) * v * (0.01 * ref["n"]) ** 2
    return dict(bill=bill, gain=bill - best, rec=1 - best / bill, best=j)


print("B. Numbers from the local formula")
pulse = [1.0]
T0 = A_T(pulse, unit(0))[1]
T1 = A_T(pulse, unit(1))[1]
T29 = A_T(pulse, unit(29))[1]
check("T_0 = 79.2785, T_1 = 79.2960, T_29 = 80.0812",
      close(T0, 79.2785, 5e-5) and close(T1, 79.2960, 5e-5) and close(T29, 80.0812, 5e-5),
      f"{T0:.4f} {T1:.4f} {T29:.4f}")
r1, r29 = recovery(pulse, unit(1)), recovery(pulse, unit(29))
check("one-year pulse: 47.86 percent at date 1, 48.37 percent at date 29",
      close(100 * r1, 47.86, 5e-3) and close(100 * r29, 48.37, 5e-3), f"{100*r1:.3f} {100*r29:.3f}")
check("date 1 to 29 adds 0.511 point; 98.94 percent of the gain at date 1",
      close(100 * (r29 - r1), 0.511, 5e-4) and close(100 * r1 / r29, 98.94, 5e-3),
      f"{100*(r29-r1):.4f} {100*r1/r29:.3f}")
check("bill loss of a one-point pulse .000771 log bp", close(logbp(pulse, unit(0)), 0.000771, 5e-7),
      f"{logbp(pulse, unit(0)):.7f}")

rows = {1: (0.0, 47.86, 48.37, 0.0, .000369, .000373),
        2: (.02, 30.04, 30.71, .0000005, .000670, .000685),
        4: (.07, 17.53, 18.28, .0000049, .001248, .001302),
        8: (.17, 10.05, 10.78, .0000393, .002332, .002500)}
for L, want in rows.items():
    a = [1.0] * L
    bill = logbp(a, unit(0))
    got = []
    for j in (L - 1, L, 29):
        rec = recovery(a, unit(j))
        got.append(rec)
    vals = [100 * got[0], 100 * got[1], 100 * got[2], bill * got[0], bill * got[1], bill * got[2]]
    ok = all(close(v, w, t) for v, w, t in zip(vals, want, (6e-3, 6e-3, 6e-3, 6e-8, 6e-7, 6e-7)))
    check(f"timing table, {L}-year pulse", ok, " ".join(f"{v:.6g}" for v in vals))
perm = [1.0] * 4000
sp = summary(perm)
check("permanent news: 1.00 percent, gain .004584, bill .457277",
      close(100 * sp["rec"], 1.00, 5e-3) and close(sp["gain"], .004584, 5e-7) and close(sp["bill"], .457277, 5e-7),
      f"{100*sp['rec']:.4f} {sp['gain']:.6f} {sp['bill']:.6f}")
delayed = [0.0, 1.0]
check("delayed pulse: payment at date 1 raises the loss by 95 percent; date 2 recovers 0.045 percent",
      close(-100 * recovery(delayed, unit(1)), 95, 0.5) and close(100 * recovery(delayed, unit(2)), 0.045, 5e-4),
      f"{-100*recovery(delayed, unit(1)):.2f} {100*recovery(delayed, unit(2)):.4f}")
cash = np.full(30, 0.04)
cash[-1] += 1
pc = cash * BETA ** np.arange(30)
pc /= pc.sum()
check("30-period 4 percent coupon bond: 46.26 percent", close(100 * recovery(pulse, list(pc)), 46.26, 5e-3),
      f"{100*recovery(pulse, list(pc)):.3f}")
for nu, want in ((0.5, 36.71), (2.0, 56.29)):
    Rn = reference(nu)
    check(f"labour curvature nu={nu}: recovery {want} percent", close(100 * recovery(pulse, unit(1), Rn), want, 5e-3),
          f"{100*recovery(pulse, unit(1), Rn):.3f}")
# geometric profiles: recovery falls with persistence
rec_geo = []
for rho in np.linspace(0, 0.99, 100):
    a = [rho ** t for t in range(3000)]
    rec_geo.append([recovery(a, unit(j)) for j in (1, 5, 29)])
rec_geo = np.array(rec_geo)
check("geometric profile: recovery at dates 1, 5, 29 falls with rho", bool((np.diff(rec_geo, axis=0) < 0).all()))
rev5 = [1.0, -0.5]
check("reversal r = .5: 87.15 percent at date 1, 67.57 percent at date 29",
      close(100 * recovery(rev5, unit(1)), 87.15, 5e-3) and close(100 * recovery(rev5, unit(29)), 67.57, 5e-3),
      f"{100*recovery(rev5, unit(1)):.3f} {100*recovery(rev5, unit(29)):.3f}")

# ---------------------------------------------------------------- C
print("C. Exact optima of the nonlinear problems (50 digits)")


def solve_plan(cells, delta, book=None, ref=R, hbar=None):
    """Exact optimum.

    cells: list of (weight, a, phi): discounted weight of the cell, spending
    profile value, and discounted face weight w_j*phi_j of an original zero
    paying in that cell (0 for a cell without a payment).
    book=None: indexed plan (only the mean budget).
    book='fixed': faces proportional to phi; both state budgets hold.
    Returns welfare (expected discounted utility), labour by state, faces."""
    nu = mpf(ref["nu"])
    beta = mpf(ref["beta"])
    g = mpf(G0)
    # reference with 50 digits
    nbar = findroot(lambda n: (n - g) * (1 - n ** (1 + nu)) / ((1 - beta) * n) - mpf(DEBT), mpf(ref["n"]))
    H = (1 - nbar ** (1 + nu)) / (1 - beta) if hbar is None else hbar
    W = [mpf(w) for w, _, _ in cells]
    gs = [[g + s * mpf(delta) * mpf(a) for _, a, _ in cells] for s in (1, -1)]
    PH = [mpf(ph) for _, _, ph in cells]
    m = len(cells)
    k0 = 1 / ((nbar - g) * nbar ** nu)
    mu0 = (k0 - 1) / (1 + nu)

    def unpack(x):
        n = [[x[s * m + i] for i in range(m)] for s in (0, 1)]
        return n, x[2 * m], (x[2 * m + 1] if book else mpf(0))

    def HX(n):
        Hs = [sum(W[i] * (1 - n[s][i] ** (1 + nu)) for i in range(m)) for s in (0, 1)]
        Xs = [sum(PH[i] / (n[s][i] - gs[s][i]) for i in range(m)) for s in (0, 1)]
        return Hs, Xs

    def F(*x):
        n, mu, lam = unpack(x)
        Hs, Xs = HX(n)
        out = []
        for s in (0, 1):
            o = 1 - s
            sign = 1 if s == 0 else -1
            for i in range(m):
                c = n[s][i] - gs[s][i]
                dH = -W[i] * (1 + nu) * n[s][i] ** nu
                du = W[i] * (1 / c - n[s][i] ** nu)
                # G = H_plus X_minus - H_minus X_plus
                dG = sign * (dH * Xs[o] + Hs[o] * PH[i] / c ** 2)
                out.append(du / 2 + mu * dH / 2 + lam * dG)
        out.append((Hs[0] + Hs[1]) / 2 - H)
        if book:
            out.append(Hs[0] * Xs[1] - Hs[1] * Xs[0])
        return out

    x0 = [nbar] * (2 * m) + [mu0] + ([mpf(0)] if book else [])
    sol = findroot(F, x0, tol=mpf(10) ** -80, maxsteps=80)
    n, mu, lam = unpack(list(sol))
    Hs, Xs = HX(n)
    welfare = sum(W[i] * (mlog(n[s][i] - gs[s][i]) - n[s][i] ** (1 + nu) / (1 + nu))
                  for s in (0, 1) for i in range(m)) / 2
    scale = Hs[0] / Xs[0] if book else None
    return dict(W=welfare, n=n, H=Hs, X=Xs, scale=scale, nbar=nbar, gs=gs)


def cells_for(a, pay=()):
    """Cells for a finite profile a (zero afterwards) and payments
    pay = {date: relative face}. Dates without payment and with equal
    spending are merged; the tail after the last listed date is one cell."""
    pay = dict(pay)
    last = max([len(a) - 1] + list(pay)) if (len(a) or pay) else 0
    cells = []
    merged = {}
    for t in range(last + 1):
        at = a[t] if t < len(a) else 0.0
        w = mpf(BETA) ** t
        if t in pay:
            cells.append((w, at, w * mpf(pay[t])))
        else:
            merged[at] = merged.get(at, mpf(0)) + w
    tail = mpf(BETA) ** (last + 1) / (1 - mpf(BETA))
    merged[0.0] = merged.get(0.0, mpf(0)) + tail
    for at, w in merged.items():
        cells.append((w, at, 0.0))
    return cells


def loss_bp(a, pay, point, hbar=None):
    delta = mpf(0.01 * point * R["n"])
    ind = solve_plan(cells_for(a, {}), delta, None, hbar=hbar)
    ordi = solve_plan(cells_for(a, pay), delta, "fixed", hbar=hbar)
    return 1e4 * (1 - BETA) * (ind["W"] - ordi["W"]), ind, ordi


def reduced_loss(a, j, point):
    """Second, separate solver for nu = 1 and one zero at date j: every date
    without a payment has labour in closed form given the multipliers, so
    four unknowns remain (two multipliers, labour at the payment date in the
    two states). Returns the loss against indexing in log bp."""
    beta, g = mpf(BETA), mpf(G0)
    delta = mpf(0.01 * point * R["n"])
    nbar = findroot(lambda n: (n - g) * (1 - n ** 2) / ((1 - beta) * n) - mpf(DEBT), mpf(R["n"]))
    Hbar = (1 - nbar ** 2) / (1 - beta)
    last = max(len(a) - 1, j)
    dates = [(beta ** t, mpf(a[t]) if t < len(a) else mpf(0)) for t in range(last + 1)]
    dates.append((beta ** (last + 1) / (1 - beta), mpf(0)))
    sg = (1, -1)

    def lab(K, gg):
        return (gg + msqrt(gg * gg + 4 / K)) / 2

    def util(n, gg):
        return mlog(n - gg) - n * n / 2

    def indexed(k):
        return sum(w * (1 - lab(k, g + s * delta * x) ** 2) for s in sg for w, x in dates) / 2 - Hbar

    k = findroot(indexed, 1 / ((nbar - g) * nbar), tol=mpf(10) ** -80)
    Wind = sum(w * util(lab(k, g + s * delta * x), g + s * delta * x) for s in sg for w, x in dates) / 2
    wj, aj = dates[j]

    def parts(mu, lam, npay):
        cpay = [npay[i] - (g + sg[i] * delta * aj) for i in (0, 1)]
        X = [wj / cpay[i] for i in (0, 1)]
        K = [1 + 2 * mu + 4 * lam * X[1], 1 + 2 * mu - 4 * lam * X[0]]
        Hs, Ws = [], []
        for i in (0, 1):
            h = wj * (1 - npay[i] ** 2)
            u = wj * util(npay[i], g + sg[i] * delta * aj)
            for t, (w, x) in enumerate(dates):
                if t == j:
                    continue
                gg = g + sg[i] * delta * x
                n = lab(K[i], gg)
                h += w * (1 - n * n)
                u += w * util(n, gg)
            Hs.append(h)
            Ws.append(u)
        return cpay, X, Hs, Ws

    def F(mu, lam, n1, n2):
        npay = [n1, n2]
        cpay, X, Hs, _ = parts(mu, lam, npay)
        out = []
        for i in (0, 1):
            o = 1 - i
            sign = 1 if i == 0 else -1
            dH = -2 * wj * npay[i]
            du = wj * (1 / cpay[i] - npay[i])
            out.append(du / 2 + mu * dH / 2 + lam * sign * (dH * X[o] + Hs[o] * wj / cpay[i] ** 2))
        out.append((Hs[0] + Hs[1]) / 2 - Hbar)
        out.append(Hs[0] * X[1] - Hs[1] * X[0])
        return out

    sol = findroot(F, [(k - 1) / 2, mpf(0), nbar, nbar], tol=mpf(10) ** -80, maxsteps=80)
    _, _, _, Ws = parts(sol[0], sol[1], [sol[2], sol[3]])
    return 1e4 * (1 - BETA) * (Wind - (Ws[0] + Ws[1]) / 2)


for a_, j_, pt_ in (([1.0], 0, 3), ([1.0], 29, 3), ([1.0, .6, .3, -.2], 3, 1)):
    l1, _, _ = loss_bp(a_, {j_: 1.0}, pt_)
    l2 = reduced_loss(a_, j_, pt_)
    check(f"two separate solvers agree: profile of length {len(a_)}, zero at date {j_}, {pt_} point(s)",
          abs(l1 - l2) < mpf(10) ** -25 * (1 + abs(l1)), f"{float(l1):.12g} and {float(l2):.12g}")

# small-shock limit against the formula, three kinds of book
tests = [("bill, one-year pulse", [1.0], {0: 1.0}, unit(0)),
         ("date-1 zero, one-year pulse", [1.0], {1: 1.0}, unit(1)),
         ("date-29 zero, one-year pulse", [1.0], {29: 1.0}, unit(29)),
         ("date-3 zero, profile (1,.6,.3,-.2)", [1.0, .6, .3, -.2], {3: 1.0}, unit(3)),
         ("equal shares at dates 0 and 1, profile (1,.5)", [1.0, .5], {0: 1, 1: 1 / mpf(BETA)}, [.5, .5]),
         ("shares (.2,.3,.5) at dates 0,2,5, profile (.3,1,.8,.4)", [.3, 1.0, .8, .4],
          {0: mpf(2) / 10, 2: mpf(3) / 10 / mpf(BETA) ** 2, 5: mpf(5) / 10 / mpf(BETA) ** 5}, [.2, 0, .3, 0, 0, .5])]
for name, a, pay, p in tests:
    ratios = []
    for point in (1.0, 0.01):
        l, _, _ = loss_bp(a, pay, point)
        ratios.append(float(l) / logbp(a, p, point=point))
    ok = abs(ratios[1] - 1) < 1e-6 and abs(ratios[0] - 1) < 5e-3
    check(f"exact loss / formula tends to 1: {name}", ok,
          f"ratio {ratios[0]:.8f} at one point, {ratios[1]:.10f} at a hundredth of a point")

# finite table of the appendix (pure date-29 zero as the 30-period book)
fin = {1: (.000771, .000398, .000373), 3: (.006942, .003584, .003358), 6: (.027778, .014348, .013429)}
for point, want in fin.items():
    lb, _, _ = loss_bp([1.0], {0: 1.0}, point)
    l29, _, _ = loss_bp([1.0], {29: 1.0}, point)
    got = (float(lb), float(l29), float(lb - l29))
    check(f"finite pulse of {point} points: bills, date-29 zero, difference",
          all(close(x, y, 6e-7) for x, y in zip(got, want)), " ".join(f"{x:.6f}" for x in got))

# permanent news: constant by branch
def permanent(point):
    """Returns (bill loss, date-29 loss, difference, cost of the
    nonnegative-claim limit) in log bp for permanent news."""
    delta = mpf(0.01 * point * R["n"])
    beta = mpf(BETA)
    g = mpf(G0)
    one = 1 / (1 - beta)
    w29 = beta ** 29
    ind = solve_plan([(one, 1.0, 0.0)], delta, None)
    # nonnegative state claims: H_plus >= 0
    capped = ind["H"][0] < 0
    if capped:
        Hbar = (ind["H"][0] + ind["H"][1]) / 2
        n_plus = mpf(1)
        n_minus = msqrt(1 - 2 * (1 - beta) * Hbar)
        Wc = (one * (mlog(n_plus - g - delta) - n_plus ** 2 / 2)
              + one * (mlog(n_minus - g + delta) - n_minus ** 2 / 2)) / 2
    else:
        Wc = ind["W"]
    bill = solve_plan([(mpf(1), 1.0, 1.0), (beta * one, 1.0, 0.0)], delta, "fixed")
    far = solve_plan([((1 - w29) * one, 1.0, 0.0), (w29, 1.0, w29), (w29 * beta * one, 1.0, 0.0)], delta, "fixed")
    f = 1e4 * (1 - BETA)
    return (float(f * (Wc - bill["W"])), float(f * (Wc - far["W"])), float(f * (far["W"] - bill["W"])),
            float(f * (ind["W"] - Wc)), capped)


permwant = {1: (.45733, .45275, .00458), 3: (3.74573, 3.70438, .04135), 6: (9.77655, 9.60997, .16659)}
permres = {}
for point, want in permwant.items():
    got = permanent(point)
    permres[point] = got
    check(f"finite permanent news of {point} points: bills, date-29 zero, difference",
          all(close(x, y, 6e-6) for x, y in zip(got[:3], want)), " ".join(f"{x:.5f}" for x in got[:4]) + f" capped={got[4]}")
check("cost of the nonnegative-claim limit: .37409 at three points, 6.75490 at six",
      close(permres[3][3], .37409, 6e-6) and close(permres[6][3], 6.75490, 6e-6),
      f"{permres[3][3]:.5f} {permres[6][3]:.5f}")
check("ratios 8.182 (three points to one) and, with the cost added back, 9.008 and 36.146",
      close(permres[3][1] / permres[1][1], 8.182, 6e-4)
      and close((permres[3][1] + permres[3][3]) / permres[1][1], 9.008, 6e-4)
      and close((permres[6][1] + permres[6][3]) / permres[1][1], 36.146, 6e-4),
      f"{permres[3][1]/permres[1][1]:.4f} {(permres[3][1]+permres[3][3])/permres[1][1]:.4f} "
      f"{(permres[6][1]+permres[6][3])/permres[1][1]:.4f}")
# first size at which the limit binds
nm = math.sqrt(1 - 2 * (1 - BETA) * R["H"])
dY = (1 - G0 - nm * (nm - G0)) / (1 + nm)
check("nonnegative-claim limit first binds at 2.075 points", close(100 * dY / R["n"], 2.075, 6e-4),
      f"{100*dY/R['n']:.4f}")
# equal discounted spending: 3-point pulse and permanent .09 point
l3, _, _ = loss_bp([1.0], {29: 1.0}, 3)
p09 = permanent(0.09)
check("equal discounted spending: indexing gains .003584 and .003667", close(float(l3), .003584, 6e-7)
      and close(p09[1], .003667, 6e-7), f"{float(l3):.6f} {p09[1]:.6f}")
check("shares at three points: 48.37 percent (pulse) and 1.10 percent (permanent)",
      close(100 * (1 - .003584 / .006942), 48.37, 2e-2) and close(100 * permres[3][2] / permres[3][0], 1.10, 6e-3),
      f"{100*permres[3][2]/permres[3][0]:.3f}")

# ---------------------------------------------------------------- D
print("D. Reversal proposition")
Cc = 2 * R["z"] * R["ng"]
Dd = 2 * R["H"] * (1 - R["ng"])
rstar = lambda s: (Cc + Dd * (1 - s)) / (BETA * Cc + Dd * s)
smax_tight = (1.001 - 1) / (1 / BETA - 1)
check("thresholds: .7381 (whole issue late), .7531 (cap .97), 1.3968 (cap .03233)",
      close(rstar(1), .7381, 5e-5) and close(rstar(.97), .7531, 5e-5) and close(smax_tight, .03233, 5e-6)
      and close(rstar(smax_tight), 1.3968, 5e-5),
      f"{rstar(1):.5f} {rstar(.97):.5f} {smax_tight:.5f} {rstar(smax_tight):.5f}")
check("no threshold below 1/beta when the late cap is at most beta/(1+beta)",
      rstar(BETA / (1 + BETA)) >= 1 / BETA - 1e-12 and rstar(BETA / (1 + BETA) + .01) < 1 / BETA)
check("face room: 3.09 percent of debt, 1.86 percent of output",
      close(100 * (1 / BETA - 1), 3.09, 5e-3) and close(100 * (1 / BETA - 1) * DEBT, 1.86, 5e-3))


def spanning(r, point):
    """Exact indexed allocation for a = (1,-r); late share and faces of the
    two-date book that funds both state budgets."""
    delta = 0.01 * point * R["n"]
    ind = solve_plan([(1.0, 1.0, 0.0), (BETA, -r, 0.0), (BETA ** 2 / (1 - BETA), 0.0, 0.0)], delta, None)
    n, gs, Hs = ind["n"], ind["gs"], ind["H"]
    q = [[mpf(1) / (n[s][0] - gs[s][0]), mpf(BETA) / (n[s][1] - gs[s][1])] for s in (0, 1)]
    det = q[0][0] * q[1][1] - q[0][1] * q[1][0]
    f0 = (Hs[0] * q[1][1] - Hs[1] * q[0][1]) / det
    f1 = (q[0][0] * Hs[1] - q[1][0] * Hs[0]) / det
    share = f1 * q[0][1] / Hs[0]
    return float(f0), float(f1), float(share), float(ind["nbar"])


zero_share = lambda r: (Cc * (1 - BETA * r) + Dd) / (Dd * (1 + r))
for point in (0.01, 1, 4):
    f0, f1, sh, nb = spanning(0.9, point)
    check(f"r = .9, {point} point(s): two positive faces fund both state budgets exactly",
          f0 > 0 and f1 > 0 and 0 < sh < 1, f"faces/Y {f0/nb:.5f}, {f1/nb:.5f}; late share {sh:.5f}")
f0, f1, sh, nb = spanning(0.9, 0.01)
check("late share tends to the zero of A(p)", close(sh, zero_share(0.9), 2e-4), f"{sh:.5f} vs {zero_share(0.9):.5f}")
f0, f1, sh, nb = spanning(0.9, 4)
check("four points: late share .69120, faces .17987 and .43298 of output",
      close(sh, .69120, 6e-6) and close(f0 / nb, .17987, 6e-6) and close(f1 / nb, .43298, 6e-6),
      f"{sh:.5f} {f0/nb:.5f} {f1/nb:.5f}")
f0, f1, sh, nb = spanning(0.5, 0.01)
check("r = .5: no positive two-date book spans (a face is negative)", min(f0, f1) < 0, f"{f0/nb:.4f} {f1/nb:.4f}")
sA = lambda a: [Cc * sum(BETA ** t * x for t, x in enumerate(a)) + Dd * x for x in a]
a1, a2 = [1.0, 0, 0], [1.0, -3, 3 / BETA]
check("profiles (1,0,0) and (1,-3,3/beta): same discounted cost, only the second has both signs",
      close(sum(BETA ** t * x for t, x in enumerate(a1)), sum(BETA ** t * x for t, x in enumerate(a2)), 1e-12)
      and min(sA(a1)) > 0 and min(sA(a2)) < 0 < max(sA(a2)))

# ---------------------------------------------------------------- E
print("E. Financing set")


def corners(J, eta, M_over_cH, F_over_cH):
    """All corners of the share set P for payment dates 0..J."""
    rows = [(-np.eye(J + 1)[i], 0.0) for i in range(J + 1)]
    rows.append((np.array([BETA ** (-j) for j in range(J + 1)]), F_over_cH))
    if eta > 0:
        for t in range(1, J + 1):
            rows.append((np.r_[np.zeros(t), np.ones(J + 1 - t)] * eta, BETA ** t * (1 + M_over_cH)))
    Am = np.array([r[0] for r in rows])
    bv = np.array([r[1] for r in rows])
    out = []
    for sub in itertools.combinations(range(len(rows)), J):
        M_ = np.vstack([np.ones(J + 1), Am[list(sub)]])
        if abs(np.linalg.det(M_)) < 1e-12:
            continue
        p = np.linalg.solve(M_, np.r_[1.0, bv[list(sub)]])
        if (Am @ p - bv).max() < 1e-10:
            out.append(p)
    return out, Am, bv


def best_corner(a, J, eta, m, f):
    cs, Am, bv = corners(J, eta, m, f)
    recs = [recovery(a, list(p)) for p in cs]
    i = int(np.argmax(recs))
    return recs[i], cs[i], Am, bv


def random_search(a, J, Am, bv, best, trials=20000, seed=1):
    rng = np.random.default_rng(seed)
    worst = -1e9
    for _ in range(trials):
        p = rng.dirichlet(np.ones(J + 1) * rng.choice([0.2, 1.0, 5.0]))
        if (Am @ p - bv).max() > 0:
            continue
        worst = max(worst, recovery(a, list(p)) - best)
    return worst


want = [("two-period menu, face room 0.1 percent", [1.0], 1, .25, 0.0, 1.001, 1.74),
        ("two-period menu, full protection, no assets", [1.0], 1, 1.0, 0.0, 2.5, 46.63),
        ("six-year pulse, seven periods, 25 percent protection", [1.0] * 6, 6, .25, 0.0, 2.5, 12.64),
        ("six-year pulse, seven periods, 92 percent protection", [1.0] * 6, 6, .92, 0.0, 2.5, 11.36),
        ("six-year pulse, seven periods, full protection, no assets", [1.0] * 6, 6, 1.0, 0.0, 2.5, 10.39),
        ("same with offset capacity of 1 percent of debt", [1.0] * 6, 6, 1.0, 0.01, 2.5, 10.50)]
for name, a, J, eta, m, f, w in want:
    rec, p, Am, bv = best_corner(a, J, eta, m, f)
    gap = random_search(a, J, Am, bv, rec)
    check(f"{name}: {w} percent; no random feasible book does better",
          close(100 * rec, w, 6e-3) and gap <= 1e-9, f"{100*rec:.3f}; best random minus corner {gap:.2e}")
rec92, p92, _, _ = best_corner([1.0], 1, .92, 0.0, 2.5)
check("92 percent protection, no assets: the whole two-period issue fits", close(p92[1], 1.0, 1e-12) and close(100 * rec92, 47.86, 5e-3))

# ---------------------------------------------------------------- F, G
folder = sys.argv[1] if len(sys.argv) > 1 else "."
rz = os.path.join(folder, "rzdatnew.csv")
if not os.path.exists(rz):
    print("F, G. SKIPPED: rzdatnew.csv not found in", folder)
else:
    print("F. Local projections from the Ramey-Zubairy file")
    with open(rz, newline="") as fh:
        rd = list(csv.DictReader(fh))
    col = lambda k: np.array([float(r[k]) if r[k] not in ("", ".") else np.nan for r in rd])
    tq = col("quarter")
    pot, ngov, pgdp, rgdp, news = col("rgdp_pott6"), col("ngov"), col("pgdp"), col("rgdp"), col("news")
    gshare = ngov / pgdp / pot
    yshare = rgdp / pot
    zn = np.full(len(tq), np.nan)
    zn[1:] = news[1:] / (pgdp[:-1] * pot[:-1])

    def projections(start=1890.0, end=2015.75, hor=40, lags=4, exclude=None, change=False):
        rowsX, rowsY, dates = [], [], []
        for i in range(lags + 1, len(tq) - hor + 1):
            if tq[i] < start or tq[i + hor - 1] > end:
                continue
            if exclude and not (tq[i + hor - 1] < exclude[0] or tq[i - lags] > exclude[1]):
                continue
            x = [1.0, zn[i]]
            for j in range(1, lags + 1):
                x += [zn[i - j], gshare[i - j], yshare[i - j]]
            if change:
                yv = (ngov[i:i + hor] / pgdp[i:i + hor] - ngov[i - 1] / pgdp[i - 1]) / pot[i - 1]
            else:
                yv = gshare[i:i + hor]
            if np.isfinite(x).all() and np.isfinite(yv).all():
                rowsX.append(x)
                rowsY.append(yv)
                dates.append(tq[i])
        X, Y = np.array(rowsX), np.array(rowsY)
        bcoef = np.linalg.lstsq(X, Y, rcond=None)[0][1]
        return bcoef, dates, X, Y

    def annual(q):
        return np.asarray(q).reshape(-1, 4).mean(axis=1)

    def decay(ann, flen=5):
        peak = int(np.argmax(ann[:4]))
        vals = ann[peak:peak + flen] / ann[peak]
        k = np.arange(len(vals))
        grid = np.linspace(0, 1, 100001)
        sse = ((vals[None, :] - grid[:, None] ** k[None, :]) ** 2).sum(axis=1)
        r = grid[int(np.argmin(sse))]
        lo, hi = max(r - 1e-5, 0), min(r + 1e-5, 1)
        for _ in range(60):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if ((vals - m1 ** k) ** 2).sum() < ((vals - m2 ** k) ** 2).sum():
                hi = m2
            else:
                lo = m1
        return peak, 0.5 * (lo + hi)

    def fitted(ann, peak, r):
        return [max(x, 0.0) for x in ann[:peak]] + [ann[peak] * r ** k for k in range(400)]

    def norm(a):
        a = np.array(a, float)
        return list(a / np.abs(a).max())

    b, dates, X, Y = projections()
    ann = annual(b)
    peak, rho = decay(ann)
    check("baseline: 461 origins, 1891Q1 to 2006Q1", len(dates) == 461 and dates[0] == 1891.0 and dates[-1] == 2006.0,
          f"{len(dates)} origins, {dates[0]} to {dates[-1]}")
    wantann = (.12283, .30253, .34871, .30653, .12224, .01354, -.03609, -.04191, -.05492, -.04430)
    check("annual coefficients as printed in the paper", all(close(x, y, 6e-6) for x, y in zip(ann, wantann)),
          " ".join(f"{x:.5f}" for x in ann))
    check("peak in year 2, fitted decay .5779", peak == 2 and close(rho, .5779, 5e-5), f"peak {peak}, rho {rho:.5f}")
    sf = summary(norm(fitted(ann, peak, rho)))
    check("Table 1 baseline: 8.58 percent, bill .004844, gain .000416",
          close(100 * sf["rec"], 8.58, 6e-3) and close(sf["bill"], .004844, 6e-7) and close(sf["gain"], .000416, 6e-7),
          f"{100*sf['rec']:.3f} {sf['bill']:.6f} {sf['gain']:.6f}")
    check("at the estimated peak of .349 point the gain is .000051 log bp", close(sf["gain"] * ann[peak] ** 2, .000051, 6e-7),
          f"{sf['gain']*ann[peak]**2:.7f}")
    s2 = summary(norm(fitted(ann, peak, rho)), last=1)
    check("two-period menu chooses bills on the fitted path", s2["best"] == 0)
    sr = summary(norm(ann))
    check("raw signed ten-year path: 12.77 percent, .003651, .000466, best date 8",
          close(100 * sr["rec"], 12.77, 6e-3) and close(sr["bill"], .003651, 6e-7) and close(sr["gain"], .000466, 6e-7)
          and sr["best"] == 8, f"{100*sr['rec']:.3f} {sr['bill']:.6f} {sr['gain']:.6f} date {sr['best']}")
    araw = norm(ann)
    Sraw = sum(BETA ** t * x for t, x in enumerate(araw))
    check("raw path: lowest value about -.16 of the peak; a zero of A would need about -7.48",
          close(min(araw), -.16, 6e-3) and close(-Cc * Sraw / Dd, -7.48, 6e-3), f"{min(araw):.4f} {-Cc*Sraw/Dd:.3f}")
    sn = summary(norm([max(x, 0) for x in ann]))
    check("raw path with negative values set to zero: 8.70 percent", close(100 * sn["rec"], 8.70, 6e-3), f"{100*sn['rec']:.3f}")
    si = summary([rho ** k for k in range(400)])
    check("immediate peak with the same decay: 27.57 percent, .002846, .000785",
          close(100 * si["rec"], 27.57, 6e-3) and close(si["bill"], .002846, 6e-7) and close(si["gain"], .000785, 6e-7),
          f"{100*si['rec']:.3f} {si['bill']:.6f} {si['gain']:.6f}")
    specs = [("post-1947", dict(start=1947.0), 237, .745, 4.45, .000372, .008357),
             ("windows not touching 1939-46", dict(exclude=(1939.0, 1946.75)), 386, .690, 10.25, .000517, .005043),
             ("eight lags", dict(lags=8), 457, .537, 9.01, .000392, None),
             ("change in purchases", dict(change=True), 461, .593, 8.06, .000392, None),
             ("eight annual bins", dict(hor=32), 469, .579, 8.57, .000416, None)]
    for name, kw, nobs, wr, wrec, wgain, wbill in specs:
        b2, d2, _, _ = projections(**kw)
        an2 = annual(b2)
        pk2, r2 = decay(an2)
        s = summary(norm(fitted(an2, pk2, r2)))
        ok = (len(d2) == nobs and close(r2, wr, 6e-4) and close(100 * s["rec"], wrec, 6e-3) and close(s["gain"], wgain, 6e-7)
              and (wbill is None or close(s["bill"], wbill, 6e-7)))
        check(f"sensitivity: {name}", ok, f"n={len(d2)} ({d2[0]} to {d2[-1]}) rho={r2:.4f} rec={100*s['rec']:.3f} gain={s['gain']:.6f}")

    # finite shock sizes on the fitted path (first two bins, peak, fitted decay, zero after year 39)
    own = [ann[0] / ann[peak], ann[1] / ann[peak]] + [rho ** k for k in range(38)]
    canon = os.path.join(folder, "estimated_path.json")
    if os.path.exists(canon):
        # the path on which the package's interval bounds are stated (its decay factor
        # comes from a bounded scalar minimizer with a tolerance of 1e-5)
        with open(canon) as fh:
            prof = [float(x) for x in json.load(fh)["relative_profile"]]
        check("own fitted path agrees with the path of the interval bounds to 1e-5",
              len(prof) == 40 and max(abs(x - y) for x, y in zip(own, prof)) < 1e-5,
              f"largest difference {max(abs(x - y) for x, y in zip(own, prof)):.2e}")
    else:
        prof = own
    for point, wbill, glo, ghi in ((1.0, .004843958, .0004157927, .0004157946),
                                   (float(ann[peak]), .000589004, .0000505579, .0000505597)):
        lb = reduced_loss(prof, 0, point)
        l29 = reduced_loss(prof, 29, point)
        gain = lb - l29
        check(f"fitted path, peak of {point:.3f} point: exact bill loss and gain of a date-29 zero inside the certified interval",
              close(lb, wbill, 6e-10) and glo - 2e-10 <= gain <= ghi + 2e-10,
              f"bill {float(lb):.9f}; gain {float(gain):.10f} in [{glo}, {ghi}]")
    # own moving-block pairs bootstrap (different random numbers from the package)
    rng = np.random.default_rng(20261207)
    nobs = len(X)
    for blk, wshare, wpeak in ((24, (3.22, 17.63), (.1466, .6669)), (40, (2.97, 17.92), (.1482, .6624))):
        res = []
        for _ in range(1999):
            st = rng.integers(0, nobs - blk + 1, int(np.ceil(nobs / blk)))
            idx = (st[:, None] + np.arange(blk)).ravel()[:nobs]
            bb = np.linalg.lstsq(X[idx], Y[idx], rcond=None)[0][1]
            an = annual(bb)
            if an[:4].max() <= 0:
                continue
            pk, rr = decay(an, 5)
            s = summary(norm(fitted(an, pk, rr)))
            res.append((s["rec"], an[pk]))
        res = np.array(res)
        lo, hi = np.quantile(res[:, 0], [.025, .975]) * 100
        plo, phi = np.quantile(res[:, 1], [.025, .975])
        ok = abs(lo - wshare[0]) < 1.2 and abs(hi - wshare[1]) < 3.0 and abs(plo - wpeak[0]) < .04 and abs(phi - wpeak[1]) < .06
        check(f"own pairs bootstrap, {blk}-quarter blocks: intervals close to the package's", ok,
              f"share {lo:.2f} to {hi:.2f} (package {wshare[0]} to {wshare[1]}); peak {plo:.4f} to {phi:.4f} (package {wpeak[0]} to {wpeak[1]})")

    print("G. War episodes")

    def episode(arrival, years, mode, actual=False):
        i = int(np.where(tq == arrival)[0][0])
        series = gshare / yshare if actual else gshare
        lev = series[i:i + 4 * years].reshape(-1, 4).mean(axis=1)
        if mode == "four":
            base = np.repeat(series[i - 4:i].mean(), years)
        elif mode == "eight":
            base = np.repeat(series[i - 8:i].mean(), years)
        else:
            tr = np.polyfit(np.arange(-20, 0), series[i - 20:i], 1)
            base = np.polyval(tr, np.arange(4 * years)).reshape(-1, 4).mean(axis=1)
        a = lev - base
        j = int(np.argmax(a))
        S = sum(BETA ** t * x for t, x in enumerate(a))
        sc = np.array([Cc * S + Dd * x for x in a])
        wt = BETA ** np.arange(years)
        tip = sc.min() / (Cc * wt.sum() + Dd)
        has_tail = j + 1 < len(a)
        return dict(base=base[0], peak=a[j], low=a[j + 1:].min() if has_tail else float("nan"),
                    drop=(lev[j] - lev[j + 1:].min()) / a[j] if has_tail else 0.0,
                    span=sc.min() < 0 < sc.max(), tip=tip)

    w = episode(1940.25, 8, "four")
    k = episode(1950.5, 8, "four")
    check("World War II row: 12.63, 48.20, 2.77, 94.25",
          close(100 * w["base"], 12.63, 6e-3) and close(100 * w["peak"], 48.20, 6e-3) and close(100 * w["low"], 2.77, 6e-3)
          and close(100 * w["drop"], 94.25, 6e-3), f"{100*w['base']:.2f} {100*w['peak']:.2f} {100*w['low']:.2f} {100*w['drop']:.2f}")
    check("Korea row: 16.98, 8.79, 5.17, 41.15",
          close(100 * k["base"], 16.98, 6e-3) and close(100 * k["peak"], 8.79, 6e-3) and close(100 * k["low"], 5.17, 6e-3)
          and close(100 * k["drop"], 41.15, 6e-3), f"{100*k['base']:.2f} {100*k['peak']:.2f} {100*k['low']:.2f} {100*k['drop']:.2f}")
    check("tipping shifts: 21.54 points (World War II), 5.58 points (Korea)",
          close(100 * w["tip"], 21.54, 6e-3) and close(100 * k["tip"], 5.58, 6e-3), f"{100*w['tip']:.2f} {100*k['tip']:.2f}")
    screens = [episode(arr, yrs, mode, act) for arr in (1940.25, 1950.5) for yrs in (6, 8, 10)
               for mode in ("four", "eight", "trend") for act in (False, True)]
    check("none of the 36 screens has scores of both signs", len(screens) == 36 and not any(s["span"] for s in screens))
    under = [-100 * episode(1940.25, yrs, mode, True)["low"] for yrs in (6, 8, 10) for mode in ("four", "eight", "trend")]
    check("largest World War II undershoot with actual GDP: 1.06 points", close(np.nanmax(under), 1.06, 6e-3), f"{np.nanmax(under):.3f}")
    z45 = zn[int(np.where(tq == 1945.5)[0][0])]
    z53 = zn[int(np.where(tq == 1953.5)[0][0])]
    check("news at 1945Q3 and 1953Q3: -21.95 and -3.13 percent of lagged potential GDP",
          close(100 * z45, -21.95, 6e-3) and close(100 * z53, -3.13, 6e-3), f"{100*z45:.2f} {100*z53:.2f}")
    bea = os.path.join(folder, "BEA_Defense_Share.csv")
    if os.path.exists(bea):
        with open(bea, newline="") as fh:
            d = {int(r["observation_date"][:4]): float(r["A824RE1A156NBEA"]) for r in csv.DictReader(fh)
                 if r["A824RE1A156NBEA"] not in ("", ".")}
        check("defence share: 1.8 (1939), 43.3 (1944), 7.6 (1948), 8.2 (1949), 15.7 (1953), 12.2 (lowest 1954-58)",
              (d[1939], d[1944], d[1948], d[1949], d[1953], min(d[y] for y in range(1954, 1959))) == (1.8, 43.3, 7.6, 8.2, 15.7, 12.2),
              f"{d[1939]} {d[1944]} {d[1948]} {d[1949]} {d[1953]} {min(d[y] for y in range(1954, 1959))}")
        check("lowest defence share 1946-49 is 7.6", min(d[y] for y in range(1946, 1950)) == 7.6)

print()
print(f"{COUNT[0]} checks.", "ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: " + "; ".join(FAILS))
