# S7 assumptions, evaluated on the val3 prediction dumps

S7 converts a per-read AUROC into a site-level AUROC under four assumptions.
This note checks each one on the rep-0 val3 dumps of the four S7 cells
(100k windows per class per cell). Numbers come from
`analysis/5mc_aggregation_assumptions/check.py` (stats.json beside it);
the script and this note were written 2026-09-11.

| Assumption | Verdict | Effect on the S7 curves |
|---|---|---|
| (1) binormal, equal variance | met for the low-label models; the 8M model's logits are skewed and heavy-tailed | none at 1k / 10k; at 8M the binormal fit understates AUROC_1 by 0.02, so the curve is conservative |
| (2a) the two strand views are independent | nearly met: within-pair correlation 0.05 to 0.15 (0.22 to 0.29 at 8M) | the k = 2 point is right to 0.002 at 1k / 10k and 0.005 high at 8M |
| (2b) reads at one site are independent | not met: reads sharing a context share 6 to 15 percent of the logit variance, and a true site shares more | the curves are upper bounds; with the measured correlation the frozen 1k readout tops out near 0.95, not 0.99 |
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
Under the model the mean of the two views is k = 2. Measured:

| cell | logit correlation within pair, pos / neg | AUROC of the two-view mean | k = 2 under the model | effective k |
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
depends on context is a shared error at that site. The dumps have no site
identity, so context is the proxy: within each class, the intraclass
correlation (one-way ANOVA ICC) of the logit grouped by the central k-mer.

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
0.95. The independent-reads curves in S7 are therefore optimistic for the
low-label models by about 0.06 at k = 8 and 0.07 at k = 32, and exact for
nothing below the 8M model. This is the assumption whose failure matters,
and the one the parked site-level analysis (alignment plus full-val3
inference) would measure directly.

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

## What this changes

The k = 2 step and the Gaussian shape are measured and fine. The
independence of reads at a site is the assumption that fails, by an amount
the dumps can bound but not pin down. The honest version of S7 draws, for
each cell, the equicorrelated curve at the 8-mer ICC beside the independent
one, and quotes the ceiling; the reply to a reviewer then reads "0.93 to
0.95 site-level for the frozen 1k readout at high coverage, 0.99 for the 10k
fine-tuned model, under a shared-context correlation measured at 0.10".
