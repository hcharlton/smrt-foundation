# Fiberseq m6A dataset

Second downstream benchmark besides CpG methylation. Source: training data
behind the fibertools m6A CNN (train-m6A-calling repo, Zenodo 7809229),
unpacked to raw npy at `data/00_raw/labeled/m6a/<stem>_npy/`. Their repo is
cloned at `~/mutationalscanning/Workspaces/chcharlton/train-m6A-calling`.

The task, stated honestly: predict fibertools' initial GMM m6A calls from a
15bp kinetics window. Not "predict m6A": the labels are model-derived and the
floor below is partly the label generator agreeing with itself.

## Source files (all verified 2026-08-26; probe scripts in the session log)

| Dir | Rows | Fibers | Pos | Converted | Why / why not |
|---|---|---|---|---|---|
| PS00109_2_npy | 91,157,133 | 236,153 | 11,770,451 (12.9%) | m6a_2_2 | 2.2 train cell (m54329U), fiber-grouped |
| PS00109_3_val_npy | 5,027,799 | 257,819 | 647,286 | m6a_2_2_cell2 | different SMRT cell, 0 fibers shared with PS00109_2: external test |
| Revio.GM12878.244.ec.6_train_npy | 10,814,644 | 115,335 | 1,420,428 (13.1%) | m6a_revio | Revio (m84008), row-shuffled |
| Revio ..._val / ..._semi_val | 3,604,882 each | 115,334/5 | ~473k | no | 100.00% of their fibers are in Revio train (row-level partition of the same molecules): leaky |
| PS00109_2_semi_train_npy | 13,673,569 | 236,153 | 1,766,059 | no | pure 15% row-subsample of PS00109_2, 100.0000% label agreement: redundant |
| PS00109_3_semi_val_npy | 5,027,799 | 257,825 | 647,132 | no | independent window draw from the same cell-2 BAM (4.99% key overlap with val, 100.0000% label agreement): redundant |
| PS00243_npy / PS00243_mrv_val_npy | 11,296,468 / 1,255,164 | 20,044 / 2,230 | 11.6% / 11.2% | no | 3.2 chemistry, out of scope |
| Revio_train_npy | 10,814,644 | 115,335 | 1,420,428 | no | byte-duplicate of Revio.GM12878.244.ec.6_train_npy (cmp, all 7 members) |

## Label provenance

One provenance class everywhere: MM/ML BAM tags from GMM-filtered ipdSummary
ipdRatios, thresholded at generation (min_ml 200 presumed for PS00109/PS00243,
244 + ec 6 for Revio, encoded in its filename). Their semi-supervised
refinement consumes these labels in memory and writes model weights and
precision tables only; no shipped label array is refined
(m6a_semi_supervised_cnn.py, config.yml: the SAME npz is sup and semi input
for 3.2 and Revio). Negatives are nucleosome-interior A/T, not a uniform
sample: chromatin-biased background.

`ip_means`/`pw_means` are per-fiber per-base (A,C,G,T) MEDIANS of the
forward-strand kinetics / 255 (m6adata.py:462-474), misnamed, never read by
their training code. Dropped by the converter.

## Window frame

- features [N, 6, 15] float64: ch 0-3 one-hot A,C,G,T (identity onto our
  token_map), ch 4/5 IPD/PW = raw u8 codec / 255.
- Center (index 7) is always T: windows are in the revcomp frame of the base
  incorporated opposite the m6A adenine. Strand handling done upstream; one
  row per site.
- Converted layout (context 32): tokens/kinetics at offsets 8-22, center T at
  offset 15 (the CpG-C slot), kinetics restored to 0-255, mask 1.0 outside
  the window. KineticsNorm applies unchanged.

## Task difficulty (probes, 2026-08-26; analysis/m6a_* folders)

- Center-IPD floor, no model (rank by features[:,4,7]): PS00109_2
  0.9843 AUROC / 0.8632 AUPR; cross-cell PS00109_3 0.9838 / 0.8584; Revio
  0.9872 / 0.9058. Transfers cross-cell nearly losslessly. Their supervised
  CNN's cross-cell AP (0.859) sits AT the floor; their final semi-supervised
  CNN reaches ~0.965 vs noisy labels. Benchmark window on 2.2: ~0.86 -> ~0.96
  AUPR. Draw the floor line in every m6A figure.
- Sequence-only logistic (60 one-hot feats, fiber-disjoint): 0.7463 AUROC /
  0.2634 AUPR vs 0.1294 chance. Chromatin-composition shortcut, real but
  secondary; positives are C/G-enriched and strongly T-depleted at +/-1.
- Linear-kinetics ladder (fiber-disjoint val): center IPD 0.8642 AUPR ->
  +center PW 0.8654 -> all IPD 0.8720 -> all IPD+PW 0.8867. Linear context
  buys +2.2pp; the remaining ~8pp to their CNN is nonlinearity + context.

## Conversion

Fiber-level split (`fiber_permutation_v1`, seed 42), persisted to
partition.csv (written last, the gwf sentinel). Registry:
`CONFIG['m6a_datasets']` in workflow.py.

```bash
gwf status -g data
gwf run m6a_2_2 m6a_2_2_cell2 m6a_revio          # conversions (CPU, MEMMAP profile)
gwf run m6a_2_2_audit m6a_2_2_cell2_audit m6a_revio_audit   # after conversions land
```

Manual invocation and full-scan audit:

```bash
source .venv/bin/activate
python -m scripts.npy_to_m6a_memmap --input_path data/00_raw/labeled/m6a/PS00109_2_npy \
    --output_path data/01_processed/val_sets/m6a_2_2.memmap \
    --config_path configs/data.yaml --chemistry sequel_ii_2.2 --overwrite
python -m scripts.audit_m6a_memmap --memmap_root data/01_processed/val_sets/m6a_2_2.memmap \
    --source_dir data/00_raw/labeled/m6a/PS00109_2_npy --config_path configs/data.yaml --sample 0
```

## Post-conversion checks

The audit target does the row-level work (routing re-derivation vs
partition.csv, per-leaf counts, full reverse-translation scan; nonzero exit on
any mismatch). Expected totals:

| Root | Rows | Pos | partition.csv height |
|---|---|---|---|
| m6a_2_2.memmap | 91,157,133 | 11,770,451 | 236,153 |
| m6a_2_2_cell2.memmap | 5,027,799 | 647,286 | 257,819 |
| m6a_revio.memmap | 10,814,644 | 1,420,428 | 115,335 |

```bash
python - <<'PY'
import json, glob
for root in glob.glob('data/01_processed/val_sets/m6a_*.memmap'):
    r = json.load(open(f'{root}/audit_report.json'))
    print(root, 'ok' if r['ok'] else 'FAILED', r['rows_checked'], 'rows,',
          r['total_mismatches'], 'mismatches')
PY
```

## Reference scoring (Phase 2b)

`scripts/score_m6a_reference.py` runs the shipped fibertools final 2.2 CNN
(TorchScript, 2,737 params, `torch.jit.load`, no dependency on their package)
over every SOURCE window and writes `<root>/reference_scores.parquet`:
source_row, split, label, leaf, shard, shard_row, score. Routing re-derived
via the converter's own helpers, so (split, label, shard, shard_row) joins
against `predict.py` dumps on (split, label, shard, row). t95 = their min
score with estimated precision >= 0.95 (semi_2_2_score_precision.tsv,
t95 = 0.6274) is stored in the parquet metadata.

```bash
gwf run m6a_2_2_refscores m6a_2_2_cell2_refscores   # any time after conversions
# manual: python -m scripts.score_m6a_reference --source_dir <npy dir> --memmap_root <root>
```

Model + table paths live in `CONFIG['m6a_datasets']` (both 2.2 roots share
the 2.2 model; Revio's own model deferred). Analysis probes, one figure per
folder, run after the refscores land:

- `analysis/m6a_label_noise/` -- suspect rates per split at t95. Expected
  ~10-18% suspect positives, <1% suspect negatives; deviations flag a
  conversion or threshold problem.
- `analysis/m6a_reference_scores_dist/` -- per-class score distributions;
  t95 should cut a low-density region, not a shoulder.
- `analysis/m6a_reference_line/` -- their CNN's AUROC/AUPR on our val2/val3 +
  cell2 test vs the center-IPD floor, both computed exactly per split at
  natural prevalence (floor read straight from the shards): the reference
  line and the overparameterization check for the pilot classifiers, which
  dwarf their 2,737 parameters.
- `analysis/m6a_pilot_vs_floor/` -- the pilot combos between those two lines:
  AUPR/AUROC vs train size, discovery-driven over the experiment dir,
  balanced dumps auto-excluded.

Robustness re-eval (after Phase 3 preds land): join each combo's
preds_val3.parquet with the sidecar on (shard, row), recompute AUROC/AUPR on
(a) all rows -- the primary, reported numbers -- and (b) the confirmed subset
(suspect positives dropped).

Decision rule: if orderings and gap signs hold on the confirmed subset, the
noisy-label conclusions stand (one-line robustness statement in the report).
If gaps flip or shrink beyond ~half, escalate to `m6a_2_2_clean.memmap`
(distilled labels, separate provenance root, never mixed with the GMM-label
roots) and rerun the baseline there. Caveat: confirmed-subset metrics are
biased toward their CNN's decision function (circularity), which is why this
is a robustness check and not the primary metric.

## Consumers

- shard_size 16384: at 12.9% positives, LabeledMemmapDataset balance=True
  (equal shard counts) lands within ~0.2% of 1:1 on train, ~1.4% on val splits.
- Pilot experiment (Phase 3): `scripts/experiments/m6a_pilot_2_2` - d768_L8
  (h12) x {random, ssl_58_best} x n {10k, 100k, 8M}. SSL checkpoints frozen
  on the CpG val1 probe (auto_best, task-blind). pred/fteval targets land on
  m6A val3 automatically via register_analysis path derivation; the config's
  `analysis: {natural_val3: true}` makes the val3 dumps full-row,
  natural-prevalence (`predict --limit 0 --no-balance --no-features`).
  Extension is config-only; SUBMIT BY NAME (group sweeps also submit the
  unrun 8M tier).

```bash
# cheap tier first (gpu-short; d768@10k is the CpG-headline delta point)
gwf run ft_m6a_pilot_2_2_random_d768_L8_n10000 ft_m6a_pilot_2_2_ssl_58_best_d768_L8_n10000 \
        ft_m6a_pilot_2_2_random_d768_L8_n100000 ft_m6a_pilot_2_2_ssl_58_best_d768_L8_n100000
# heavy tier when gpu-h200 clears
gwf run ft_m6a_pilot_2_2_random_d768_L8_n8000000 ft_m6a_pilot_2_2_ssl_58_best_d768_L8_n8000000
# per-combo natural-prevalence dumps as combos land, then the figure
gwf run pred_m6a_pilot_2_2_random_d768_L8_n10000   # ... one per finished combo
python analysis/m6a_pilot_vs_floor/plot.py
```

## Metrics (pre-registered 2026-08-27, methodology.md)

- Primary: AUPR at natural 12.9% prevalence on FULL val3. Secondary: AUROC
  (expected ~0.98-0.99 everywhere; never the headline).
- One table = one row set and prevalence: floor, reference CNN, and combos
  are all full-split natural-prevalence. fteval's balanced test_auprc never
  enters the table.
- A combo counts only where it clears the per-split floor; report position
  in the floor -> reference window and the SSL-random gap per n.
- Measured window on val3 (analysis/m6a_reference_line): floor -> their CNN
  in AUPR, exact per split, natural prevalence.
- Manual cross-cell eval on the cell-2 test set (natural prevalence):

```bash
python -m scripts.predict \
    --pos-data data/01_processed/val_sets/m6a_2_2_cell2.memmap/pos/test \
    --neg-data data/01_processed/val_sets/m6a_2_2_cell2.memmap/neg/test \
    --split-name test --limit 0 --no-balance --no-features \
    --checkpoint <combo>/best_ckpt.pt --out <combo>/preds_cell2_test.parquet
```

## Caveats for the report

- Label noise (measured 2026-08-27, analysis/m6a_label_noise): 79% of 2.2
  label-positives are confirmable at t95 (suspect positives ~21.0% on every
  split, split-invariant; ~22.5% on cell2; suspect negatives ~0.5%). Above
  the ~10-18% band their iteration curves implied, but split-invariance plus
  the byte-exact audits point at label noise, not conversion error. Expect a
  ceiling well below 1.0 and do not compare absolute numbers to their
  (fiber-leaky) 0.9996 AUPR.
- The floor and the sequence shortcut mean a large share of any model's score
  is center IPD plus chromatin composition; the benchmark's discriminative
  range is the ~10 AUPR points above the floor.
- The Phase 2b sensitivity machinery (reference scoring, confirmed-subset
  re-eval, decision rule) is in the Reference scoring section above; the
  escalation path is a separate distilled-label root, never mixed with these
  GMM-label roots.
