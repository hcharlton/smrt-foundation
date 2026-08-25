# Research Status

*Last updated: 2026-08-25*

## Active objective

**Part A report.** Hand-in **2026-10-09**, defense **2026-10-22**. The compute phase
is over; remaining work is consolidation, a small number of careful training runs,
and the analysis that backs the report.

Headline result to defend: **fine-tuning an ssl_58 autoencoder encoder buys ~+0.1
AUROC at n=10k labelled samples over pure supervision**, decaying to ~0 at n=8M.

Tissue provenance remains paused (see `docs/negative_results.md` 2026-05-07).

Execution follows the phased plan at
`~/.claude/plans/analyze-workflow-py-in-the-distributed-sedgewick.md`.
**Phases A, A2, B, C, D, E are DONE. Next: grid submission (user), then F (plots).**
The plan file carries the verified per-phase state; read it before executing F.

## Compute

GenomeDK: 2 nodes x 4 H200 (`gpu-h200`; single-node = 4 GPUs), plus L40S
(`gpu-l40s` 7-day cap but deep-queued; `gpu-short` = L40S, schedules immediately,
**2h walltime cap** per sinfo). Gefion grant expired 2026-05-14. SSL runs must
stage data to `$TMPDIR` (GenomeDK reclaims poorly-utilized GPU jobs).

## Workflow: 87-target gwf DAG, groups data / ssl / finetune / analysis

Phase E (uncommitted config-only edit) extended finetune_example to the full 3x4
grid: archs d128_L4 {128,4,2} / d256_L8 {256,8,4} / d512_L8 {512,8,8} /
d768_L8 {768,8,12} x inits {random, ssl_58_best} x n {10k, 100k, 8M}. d128_L4
n_head is 2 to match its pretraining (a wrong head count loads silently and just
computes worse attention; comment is in the config). Gate snapshot 03 vs 02
clean: exactly 26 new targets (12 ft + 12 pred shouldrun, 2 reprobe completed at
registration), no pre-existing state flips. This gate is the A2-deferred status
re-check, so the submission precondition has PASSED.

Short-queue routing (post-E addendum): `resources_by_train_size` in the config,
shallow-merged over `resources` per combo by register_finetune. n=10k/100k ft
combos -> gpu-short / 2h (minutes of compute, dominated by per-job overhead;
keeps gpu-h200 fairshare for the runs that need it); n=8M stays gpu-h200 / 12h.
Verified on target.options; snapshot 04 identical to 03. Watch the first
gpu-short run's elapsed time: if d768 n=100k crowds the 2h cap, flip that size
back to gpu-h200 or trim `val_limit` (eval volume dominates small-n wall time).

- **`workflow.py`** registry + wiring: `CONFIG` datasets, `FINETUNE_EXPERIMENTS`,
  `SSL_EXPERIMENTS`, `register_*` functions, `combo_out_dir` (single definition of
  the run-dir join; finetune outputs and analysis inputs both use it, so the DAG
  edges form structurally).
- **`templates.py`** one template per job kind. `ANALYSIS_WALLTIME = 02:00:00`
  (the gpu-short partition cap; the planned 4h fteval walltime was unsubmittable).

Phase D (commit e232f54) added the analysis half:

- **`scripts/predict.py`**: standalone inference dump to parquet. Columns: split,
  label, shard, shard_file, row, logit, prob; seq/kin1/kin2/mask as list[f32]
  length-32 (exact post-KineticsNorm model input; `--no-features` to skip); run
  metadata (arch_name, init_name, train_size, step). Row identity is deterministic
  (`balance=True`, shuffle=False, first-N per class, no seed), so
  `--split-name train --limit <train_size>` reproduces a run's training subset
  exactly (verified tensor-identical in the smoke).
- **`scripts/utils/load_classifier.py`**: `load_classifier_ckpt` for both
  checkpoint generations ('arch' = finetune.py, 'arch_cfg' = legacy ds_grid_v3
  via lazy import; both bundle norm stats).
- **`scripts/ft_eval.py`**: evaluate uses load_classifier_ckpt (module-level
  ds_grid_v3 import gone); `_collect_results` walks both layouts (5-level legacy
  recipe dirs + 4-level finetune.py flat, recorded as recipe='flat').
- Targets: 12 `pred_finetune_example_*` + `fteval_finetune_example`, group
  `analysis`, gpu-short / 1 GPU / 2h. Explicit data inputs: finetune, pred, and
  fteval targets declare the memmap ROOT dirs (the producer outputs; split subdirs
  would silently not form edges). Reprobe targets deliberately declare no data
  inputs (trust-the-CSVs; an edge would flip them stale).
- Gates: snapshots `scratch/gwf_gate/00-02` (name<TAB>state via
  `gwf status -f default | awk '{print $2"\t"$3}' | sort`); all assertions empty,
  48 pre-existing states preserved, edges verified with `gwf info`.
- Tests: `tests/test_predict_eval.py` 8/8 (identity round trip, both results
  layouts, both checkpoint generations). CPU smokes passed (val3 dump + training
  subset reproduction). Smoke fixture: `scratch/ft_smoke/`.

## Partition facts (record in methodology.md at Phase I)

- **s53/54 trained on the FOUR-way split** (their configs use val2, which the old
  two-way layout never had). val3 is disjoint from their training pool by
  construction, contingent on the A2 rebuild reproducing the Gefion partition
  (same script, seed 42, default fractions, same zarr; partition_reprobe_test_1's
  match is supporting statistical evidence, not proof). fteval on legacy ckpts and
  the Phase F s53 overlay stand.
- **Two-way-trained models (e.g. supervised_20) must NEVER be scored on val3**:
  legacy `RandomState.choice(replace=False)` equals a permutation prefix
  (verified empirically), so old-train = perm[0.2N:] contains val3 entirely.
- **d768 probe tail patch IN FLIGHT**: `size_d768_L8_long` has 571 checkpoints
  but its probe CSV stopped at step 3,930,000 (394 rows). The user chose to
  patch: job 59392175 (`sbatch scratch/reprobe_d768_tail.sh`, gpu-short) is
  appending the 177 missing rows (398/571 as of 2026-08-25 morning; incremental,
  CSV flushed per row). Resubmit until the log's startup line says "0 to
  process" (~3 submissions of the 2h cap). Must FINISH before the ssl_58_best
  d768 ft jobs start: auto_best resolves the ArgMax at run time from the CSV.
  d128/d256/d512 targets are unaffected. Record the decision at Phase I.
  d128/d256/d512/d1024 curves are complete.

## Established CpG results

| Result | Experiment | Notes |
|--------|-----------|-------|
| Supervised baseline ~82% top-1 | supervised_20 | DirectClassifier d=128/L=4, full ds; never eval on val3 |
| Autoencoder is the only SSL family with positive transfer | ssl_24/25/29/30/58 | contrastive variants (ssl_50-57) failed or collapsed |
| ssl_58 autoencoder grid, best probe ~0.71 at d768 | ssl_58_*_long | small-RF masked autoencoder; auto_best picks best-probe milestone |
| Best fine-tune ~0.80-0.81 acc / 0.89 AUROC at n=8M | supervised_53/54 | ssl_58 init ~= random at full data |

F-series findings that shape the current recipe (detail in experiment_log /
negative_results 2026-07-07): lpft_lldr's 0.50 was an optimizer-after-compile bug,
not a result; uniform LR 3e-4 + short schedule beats 3e-3 at d768; methods
(midlayer/decoder_init/big_head) do not differentiate at n=8M; SSL lift is
low-n only (+7pp AUROC at 10k); best-val-checkpoint selection is load-bearing
(late accuracy collapse, AUROC holds). The genuinely-decoupled recipe
(head 3e-3 / enc 3e-4) is the finetune_example default, first testable now.

## Next steps

1. User commits the Phase E config edit + docs (handover block delivered), and
   babysits the d768 tail job to completion (resubmit until "0 to process").
2. Submit: `ft_finetune_example_ssl_58_best_d128_L4_n10000` first. It now lands
   on gpu-short, so one job validates the new arch entry, the n_head=2 encoder
   load, auto_best against an untouched dir, AND the L40S/2h fit. Optionally
   d768_n8000000 as the H200 spec check. Then `gwf run -g finetune`, then
   `-g analysis` when results land. ssl_58_best d768 targets wait for the tail
   patch.
3. Then F (plot folders), G (dead-weight sweep), H (gdk SSL resubmission), I (docs).

## Pending / in-flight (SSL side)

| Experiment | Status |
|-----------|--------|
| ssl_58_autoencoder_grid/*_long | Feed auto_best; d768 probe curve incomplete (see above) |
| ssl_size_d768_L8_long_gdk | cancelled (gn-1003 failed-GPU state); Phase H resubmits, exclude-node contingency in plan |
| ssl_59_mae, ssl_60_ctx1024, ssl_61_dual_sample | Built pre-expiry; status unverified on GenomeDK |
