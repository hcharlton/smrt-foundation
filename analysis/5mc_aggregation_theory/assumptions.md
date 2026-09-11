# Aggregation theory: assumptions evaluated on the val3 prediction dumps

Status (2026-09-11). This figure was supplement S7 until the user's review
the same day: the one-state-per-site model describes the benchmark
libraries, bacterial motifs and clonal CpGs, not allele-specific or
cell-mixed CpGs and not Fiber-seq m6A, so it left the manuscript and lives
here as a diagnostic (docs/methodology.md 2026-09-11). "S7" below is kept
as the figure's name; the plot is `plot.py` beside this note, and its
stats.json carries the heterogeneous-site generalisation (fraction
standard error sqrt((f (1 - f) + 1 / d'^2) / k), coverage multiplier
1 + 4 / d'^2 against a perfect caller, context floor sqrt(rho) / d').

S7 converts a per-read AUROC into a site-level AUROC under a binormal model
with one free parameter, the fraction rho of the per-view variance shared by
the views covering a site. This note checks the model's assumptions on the
rep-0 val3 dumps of the four S7 cells (100k windows per class per cell).
Numbers come from `analysis/5mc_aggregation_assumptions/check.py`
(stats.json beside it, read by the S7 script); the script and this note
were written 2026-09-11 and the note revised the same day after the figure
was reworked to draw the equicorrelated model.

## Summary

The Gaussian shape and the two-view step are measured and hold. The
independence of the views at a site is the assumption that fails, by an
amount the dumps can bound but not pin down: within one class, reads that
share an 8-mer context share about 10 percent of their logit variance, and
a site shares more than its 8-mer. S7 therefore draws a band per cell, from
the independent model (rho = 0) down to the measured rho, and states the
ceiling at unlimited coverage. S7 starts each cell from its mean val3 AUROC
over replicates; the tables below are computed on the rep-0 dump, so their
ceilings differ slightly from the figure's (rep 0 of the d128 cell is a
high draw, 0.641 against a mean of 0.618). At the figure's values: for the
frozen d768 readout trained on 1k labels (0.707) the ceiling at its rho of
0.10 is 0.95, and 0.99 is out of reach, since under rho = 0.10 a ceiling of
0.99 needs a per-read AUROC of 0.769 and 0.95 needs 0.699; reaching 0.95
takes about 80 molecules at that rho against 5 under independence. For the
d128 frozen readout (0.618, rho 0.09) the ceiling is 0.84 and neither
target is reachable. The 10k fine-tuned model (0.766, rho 0.08) reaches
0.95 at 4 molecules and 0.99 at 24; the 8M model (0.893) reaches 0.99 with
3. The reply to "is 0.7 per-read AUROC useful" is therefore: 0.93 to 0.95
site-level at high coverage for a single global threshold, with the true
position inside the band, and only the parked site-level analysis
(alignment plus full-val3 inference) can place it.

| Assumption | Verdict | Effect on the S7 curves |
|---|---|---|
| (1) binormal, equal variance | met for the low-label models; the 8M model's logits are skewed and heavy-tailed | none at 1k / 10k; at 8M the binormal fit understates AUROC_1 by 0.02, so the curve is conservative |
| (2a) the two strand views are independent | nearly met: within-pair correlation 0.05 to 0.15 (0.22 to 0.29 at 8M); the pair AUROC sits within 0.01 of the independent prediction | the m = 1 point is right to 0.01; the pair cannot distinguish rho = 0 from rho = 0.1 (section 2c) |
| (2b) reads at one site are independent | not met: reads sharing a context share 6 to 15 percent of the logit variance, and a true site shares more | the rho = 0 edge of each band is an upper bound; at the measured rho the frozen 1k readout tops out near 0.95, not 0.99 |
| (3) one state per site | holds on the benchmark by construction, with a caveat about batch; does not hold in a native genome | none for the benchmark statement; in deployment the target is a fraction, not a class |
| (4) AUROC_1 is the balanced, single-view val3 AUROC | met | none |

## (1) Binormal scores with equal variance

The model needs Gaussian logits with a common standard deviation in both
classes. Per class, the dumps give:

| cell | sd ratio pos / neg | skew pos / neg | excess kurtosis pos / neg | AUROC_1 rank | AUROC_1 binormal | TPR at FPR 0.1, empirical / binormal |
|---|---|---|---|---|---|---|
| d128 frozen 1k | 1.01 | +0.25 / +0.03 | +0.77 / +0.60 | 0.641 | 0.640 | 0.214 / 0.221 |
| d768 frozen 1k | 1.09 | +0.23 / +0.18 | -0.06 / +0.02 | 0.703 | 0.705 | 0.310 / 0.327 |
| d768 fine-tuned 10k | 0.91 | -0.21 / -0.13 | +0.01 / -0.35 | 0.772 | 0.774 | 0.405 / 0.386 |
| d768 fine-tuned 8M | 1.06 | +0.95 / -0.89 | +1.63 / +2.30 | 0.890 | 0.870 | 0.665 / 0.632 |

For the three low-label cells the standard deviations agree within 10
percent, skew and kurtosis are small, the binormal AUROC matches the rank
AUROC within 0.003 and the ROC agrees within 0.02 at every operating point.
The assumption is met where S7 makes its point. The 8M model is different:
the two classes skew away from each other and have heavy tails, the
binormal fit gives 0.870 for a rank AUROC of 0.890, and the empirical ROC
sits above the binormal one. S7 uses the rank AUROC as AUROC_1, so for that
cell the curve starts from the right number and the Gaussian averaging
argument is, if anything, conservative.

## (2a) The two strand views of one molecule

Each site contributes two windows, the forward view and its reverse
complement, stored as adjacent rows (100 percent of pairs in every dump).
Under the model the mean of the two views is k = 2, which is one molecule
on the S7 axis. Measured:

| cell | logit correlation within pair, pos / neg | AUROC of the two-view mean | k = 2 under independence | effective k |
|---|---|---|---|---|
| d128 frozen 1k | 0.13 / 0.15 | 0.686 | 0.695 | 1.8 |
| d768 frozen 1k | 0.09 / 0.09 | 0.776 | 0.775 | 2.0 |
| d768 fine-tuned 10k | 0.06 / 0.07 | 0.856 | 0.855 | 2.0 |
| d768 fine-tuned 8M | 0.23 / 0.29 | 0.954 | 0.959 | 1.9 |

The views share the molecule, its polymerase and its number of passes, yet
their errors are close to independent for the low-label models, and the
first aggregation step of S7 is measured, not assumed. The 8M model
correlates the two views more (it has learned more of the molecule-level
signal), and the pair is worth 1.9 reads rather than 2.

## (2b) Reads covering one site

Reads at a site share its sequence context, and any part of the logit that
depends on context is a shared error at that site under a single global
threshold. The dumps have no site identity, so context is the proxy: within
each class, the intraclass correlation (one-way ANOVA ICC) of the logit
grouped by the central k-mer.

| cell | ICC by 6-mer, pos / neg | ICC by 8-mer, pos / neg | site AUROC at k = 8, model / equicorrelated (8-mer) | at k = 32 | ceiling as k grows |
|---|---|---|---|---|---|
| d128 frozen 1k | 0.07 / 0.07 | 0.10 / 0.08 | 0.807 / 0.786 | 0.955 / 0.850 | 0.88 |
| d768 frozen 1k | 0.06 / 0.07 | 0.10 / 0.10 | 0.938 / 0.875 | 0.999 / 0.929 | 0.95 |
| d768 fine-tuned 10k | 0.07 / 0.04 | 0.10 / 0.05 | 0.982 / 0.955 | 1.000 / 0.989 | 0.996 |
| d768 fine-tuned 8M | 0.08 / 0.11 | 0.13 / 0.15 | 1.000 / 0.993 | 1.000 / 0.999 | 0.999 |

With a shared fraction rho of the variance, the mean of k reads has
variance rho + (1 - rho) / k in units of the per-read variance, so
AUROC_k = Phi(Phi_inv(AUROC_1) / sqrt(rho + (1 - rho) / k)) and the ceiling
is Phi(Phi_inv(AUROC_1) / sqrt(rho)). The ICC grows with context length
(6-mer to 8-mer adds 0.03 to 0.05), and a real site shares the full 32-mer
and its flanks, so rho at a site is at least the 8-mer value and the
ceilings above are upper bounds. For the frozen d768 readout trained on 1k
labels a ceiling of 0.99 would need rho below 0.05; the measured 0.10 gives
0.95. The independent-reads curves are therefore optimistic for the
low-label models by about 0.06 at k = 8 and 0.07 at k = 32, and exact for
nothing below the 8M model. This is the assumption whose failure matters,
and the one the parked site-level analysis (alignment plus full-val3
inference) would measure directly.
The ceilings in this table start from the rep-0 AUROC_1; S7 starts from
the mean over replicates (0.618 / 0.707 / 0.766 / 0.893), which gives
0.84 / 0.955 / 0.995 / 0.9995.

## (2c) The two checks above are the same correlation seen at different k

The two views of a molecule cover the same site, so under the model their
correlation is at least rho. The measured within-pair correlations (0.06
to 0.14 for the low-label cells) are indeed close to the 8-mer ICC (0.08 to
0.10). The pair AUROC then ought to sit at the correlated prediction, and
it does not clearly do so:

| cell | AUROC_1 (rep 0) | pair AUROC measured | predicted, rho = 0 | predicted at the pair correlation | predicted at the 8-mer rho |
|---|---|---|---|---|---|
| d128 frozen 1k | 0.641 | 0.686 | 0.695 | 0.683 | 0.687 |
| d768 frozen 1k | 0.703 | 0.776 | 0.775 | 0.765 | 0.764 |
| d768 fine-tuned 10k | 0.772 | 0.856 | 0.855 | 0.847 | 0.845 |
| d768 fine-tuned 8M | 0.890 | 0.954 | 0.959 | 0.939 | 0.948 |

The d768 cells land on the independent prediction, the d128 and 8M cells
between the two. The spread between the predictions is 0.01, the same size
as the binormal fit's ROC error, so at k = 2 the dumps cannot tell rho = 0
from rho = 0.1. At k = 64 (32 molecules) the same rho moves the site-level
AUROC of the frozen d768 1k readout from 1.00 to 0.94. The two-view step
therefore confirms the shape of the model but says nothing about the
parameter that sets the ceiling; the ceiling stays a model statement.

## (3) One state per site

On the benchmark every window in a library carries that library's label, so
a site has one state unless the positive library is incompletely
methylated. Treating the negative library as pure, the fraction of the
positive library that scores like it is at most
min over t of P_pos(logit < t) / P_neg(logit < t): 0.24 for the d128
frozen 1k model, 0.15 for d768 frozen 1k, 0.03 for the 10k model and 0.000
for the 8M model (no positive-library window scores below the negatives'
first percentile). The bound tightens with the model and is not evidence of
a large unmethylated component. Two caveats. The bound assumes methylated
windows never score in the negatives' extreme tail, which the 8M model's
separated, skewed classes support. And the two libraries are different SMRT
cells, so a model that separates them may be reading batch as well as
methylation; the bound cannot distinguish the two, which is the paper's
stated one-batch-per-benchmark limitation.

In a native genome the assumption fails by design: allele-specific and
cell-mixed sites carry a methylation fraction, the site-level quantity is
that fraction, and the relevant error is on its estimate rather than on a
class label. S7's curves describe homogeneous sites only.

## (4) What AUROC_1 is

Each S7 curve starts from the mean over replicates of the balanced val3
AUROC in ft_metrics.parquet, one strand view per window. The rep-0 dumps
(200k rows) reproduce the rep-0 fteval endpoints (1M rows) within 0.006 in
every cell. Balance does not matter for AUROC; the benchmark's natural CpG
prevalence (24.9 percent positive) would change precision, not this curve.

## (5) What the context ICC bounds, and in which direction

The 8-mer ICC enters S7 as rho, and it is a bound in two opposite senses.
It is a lower bound on the fraction shared at a site: reads at a site share
the whole 32-mer window and its flanks, and the ICC rises with context
length (section 2b), so the site-level rho for a global-threshold caller is
at least the 8-mer value. It is at the same time an upper bound on the
irreducible shared error: the component it measures is a deterministic
function of the known sequence, so a caller that calibrates site scores
per context (per-context thresholds, or a context-aware site model) can
remove part of it, which moves the operating curve back toward the rho = 0
edge. The band in S7 panel a is the region between these two readings for
the low-label models; the solid edge is what a single global threshold
gets, the dashed edge is what perfect per-context calibration with no
residual site-level correlation would get. Neither edge is measured at the
site level. The 8M model is the one cell where the distinction does not
matter (ceiling 0.999 either way).
