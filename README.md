# Ordinary debt offers little insurance against persistent fiscal news: estimated spending responses and an exception for reversals

Tohid Atashbar. Version 1.1, 23 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24916923 (all versions). Version 1.1:
https://doi.org/10.5281/zenodo.25580085 . Previous version, 1.0: https://doi.org/10.5281/zenodo.24916924 .

This is ongoing work. For the most recent version, check https://github.com/tatashbar/debt-maturity-fiscal-news-insurance.

## Changes in version 1.1

- The hypothesis of Theorem 1 in version 1.0 was not sufficient. It asked that the limit on continuing par be slack for a
  book of bills only. The limit must be slack at a book whose shares attain the minimum in the formula. The hypothesis has
  been corrected, and a variant for a par limit that binds is proved in the appendix.
- The six proofs that were outlines in version 1.0 are given in full: two steps of the proof of Theorem 1, and the lower and
  upper bounds of the two sharper rates (Propositions 3 and 4).
- The programs that test these proofs are in `code/proof_checks/`.
- No number changed. The two figures are drawn in grey.

## What this is

A paper (`paper/fiscal_news_maturity.pdf`, 29 pages, with its LaTeX source and figures), the programs that
check its statements and produce its tables (`code/`) and the logs of a full run (`outputs/`).

## The question

Fiscal news changes the value of government bonds, so a government can use ordinary debt of different
maturities to insure its budget. With enough maturities and very large long and short positions this can
replace state-indexed debt completely. How much is left when the government can hold only a positive book of
ordinary bonds up to a finite maturity, under a face limit, protection of dated payments and a limit on
public assets?

## What is in the paper

- A formula. In a Ramsey economy with log consumption and one date of fiscal news, the welfare loss of the
  best ordinary book relative to indexed debt is, to second order in the size of the news,
  `h d^2 / 8` times the minimum of `A(p)^2 / T(p)` over the shares `p` that the limits allow (Theorem 1).
  When `A` has one sign the minimum is at a corner. The formula separates the date of a payment relative to
  the spending episode from duration.
- A calibration to the response of United States government purchases to narrative military news (data of
  Ramey and Zubairy 2018). For news of 1 percent of lagged potential GDP the annual response peaks at 0.349
  percentage point. A menu of maturities up to 30 years recovers 8.58 percent of the loss under bills alone,
  which is 0.000051 log basis point. With an immediate peak and the same estimated decline the share is
  27.57 percent. A moving-block bootstrap gives 3.22 to 17.63 percent for the share.
- Timing. A one-year pulse: 48.37 percent, of which 98.94 percent is obtained from a bond that pays one year
  after the news. Permanent news: 1.00 percent. The share falls with persistence.
- An exception. If a rise in spending is followed by an anticipated cut of more than a threshold (.7381 of
  the rise in the benchmark, when the whole issue can be placed late), two positive maturities replace
  indexed debt exactly (Proposition 1).
- The Second World War and the Korean War do not pass the reversal test in any of 36 variants. Purchases
  fell sharply from their peaks, but they stayed above a baseline without mobilization.
- A floor. With a face limit, a protected fraction of each dated payment and bounded public assets, the loss
  is of the order of the squared shock at every maturity ceiling (Proposition 2). Two sharper rates are
  proved as well (Propositions 3 and 4).
- Bounds at finite shock size in interval arithmetic: on the estimated path the gain from maturity is
  between .0000505579 and .0000505597 log basis point, over all positive books.

## What is known and is used as such

- Optimal taxation with state-contingent debt: Lucas and Stokey (1983). Tax smoothing without it: Barro
  (1979); Aiyagari, Marcet, Sargent and Seppälä (2002).
- That non-contingent debt of enough maturities replaces contingent debt, with very large positions:
  Angeletos (2002); Buera and Nicolini (2004).
- That persistence weakens the maturity hedge: Angeletos (2002); Faraglia, Marcet and Scott (2010). The
  paper adds the counterpart for a positive book: a closed form for the share recovered, its decline in
  persistence, and its value on an estimated path.
- Limits on positions: Lustig, Sleet and Yeltekin (2008); Nosbusch (2008); Faraglia, Marcet, Oikonomou and
  Scott (2019). Second-order approximations of Ramsey plans: Bhandari, Evans, Golosov and Sargent (2017).
- The news data and their identification: Ramey (2011, 2016); Ramey and Zubairy (2018). The measured share
  of fiscal shocks absorbed by debt returns in Berndt, Lustig and Yeltekin (2012), about 9 percent, is a
  different object from the 8.58 percent of this paper.
- We did not find an earlier statement of the formula of Theorem 1, of the reversal threshold, or of the floor.

## Limits

- One economy: log consumption, linear production, a proportional labour tax, real debt, commitment, two
  equally likely states and a single date of news.
- The formula is local. The theorem gives no bound on the remainder at a given shock size, and the horizon is
  fixed as the shock shrinks. Exact computations confirm the formula for particular books and sizes.
- The calibration translates a reduced-form response of purchases into the model. It is not a causal
  estimate of welfare. It depends on the geometric extension of the estimated path, and the shares depend on
  preferences (36.71 to 56.29 percent for a one-year pulse as the curvature of labour disutility goes from
  .5 to 2).
- The tests on the two wars use realized paths against assumed baselines. They do not identify beliefs at
  the date of mobilization.
- The floor and the sharper rates are rates; their constants are not computed, and those of the upper bounds can
  be large.
- The interval bounds come from the original programs. Their logic was examined; they were not derived
  again line by line. The independent program agrees with them for bills and for a zero at year 29.
- The face, protection and asset limits are constraints of the model, motivated by actual rules but not
  measured from them.

## How to check

Python 3 with the packages in `code/requirements.txt`.

```
cd code
python independent_checks.py replication

cd replication
python fetch_rz.py
python verify_all.py
```

- `independent_checks.py` uses none of the other programs. It recomputes every number that comes from the
  formula, solves the exact nonlinear problems in 50-digit arithmetic by two separate methods, computes the
  exact two-date books of Proposition 1, enumerates the corners of the financing set, estimates the local
  projections again, runs a bootstrap with its own random numbers and repeats the tests on the two wars. It
  ends with `84 checks. ALL PASSED` and takes about five minutes. The parts that use the data are skipped
  with a notice if `rzdatnew.csv` is absent.
- `code/proof_checks/` holds two programs that test the proofs of version 1.1: `python test_theorem.py` (the exact
  problem over all books with the limits imposed, against the formula) and `python test_rates.py` (the inequalities,
  plans and rates of the appendix on sharper rates). Each ends with `ALL PASSED`.
- `code/replication/` holds the original programs and their saved outputs (the `.json` files).
  `verify_all.py` runs the calibration, the two resampling exercises, the episode tests, the vertex
  enumeration in rational arithmetic, the exact reversal books and the interval bounds, and compares the
  results with the saved outputs (about three minutes).
- Data. This repository does not redistribute the data file of Ramey and Zubairy. `fetch_rz.py` downloads
  the authors' archive from the link on their page (https://valerieramey.stanford.edu/research), extracts
  `rzdatnew.csv` and checks its SHA-256
  (`433ba651f862ec40c5ebee3a533dbd93e2a91011c27fa3e486b4644b9be2d8af`). The file can also be taken from
  the authors' archive by hand and placed in `code/replication/`. The series of the Bureau of Economic
  Analysis (`BEA_Defense_Share.csv`, FRED series A824RE1A156NBEA) is included.
- `code/plot_figures.py replication/empirical.json ../paper` draws the two figures.
- `outputs/` holds the logs of one run of both programs (Python 3.11 with numpy 2.4.2, scipy 1.17.1,
  mpmath 1.3.0, matplotlib 3.11.0, on Windows).

To rebuild the paper: `pdflatex fiscal_news_maturity.tex`, three times, in `paper/`.

## How this work was carried out

During the preparation of this work the author used AI tools (Astra 6.2, OpenAI, and Claude Fable 5.2 and Claude Opus 5.6,
both Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, to assist with derivations, checking, programming and drafting.
Claude Opus 5.6 was used for the proofs completed in version 1.1. The author reviewed and verified the content and takes
full responsibility for it. Not yet peer reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`. The data of Ramey and Zubairy
are theirs and are not part of this repository.

## How to cite

Atashbar, T. (2026). *Ordinary debt offers little insurance against persistent fiscal news: estimated spending responses and an exception for reversals.* Version 1.1, 23 December 2026. https://doi.org/10.5281/zenodo.24916923 (all versions); https://github.com/tatashbar/debt-maturity-fiscal-news-insurance.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
