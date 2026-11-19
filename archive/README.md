# archive/

Retired code, configs and diagnostics. Nothing here is run by the live workflow; nothing here
is deleted, because every entry once was or produced a result that tracking/experiment_log.md
cites by its original path.

## Layout and rules (since 2026-10-13)

- An entry lives at `archive/<top-level dir>/<same relative path>`: `archive/scripts/`,
  `archive/tests/`, `archive/analysis/`, `archive/report/`, `archive/notebooks/`,
  `archive/experiments/`, `archive/configs/`, `archive/smrt_foundation/`.
- Every entry has a row in the tables below: path, when it was archived, where it came from,
  why, and what replaced it. Add the row in the same commit as the move. The commit hash of a
  move is `git log --diff-filter=A -1 -- archive/<path>`.
- Paths quoted in tracking/ keep their original spelling; this file maps old to new.
- Archived scripts are not maintained: they import modules and read stores as they were on the
  day of the move (the `_shared_train.py` sibling of an SSL run, `archive/configs/supervised.yaml`,
  the v2 stores). Run them from a checkout of the retiring commit if ever needed.

Still live inside this directory, never moved:

- `archive/training_logs/ssl` (untracked, 32 GB): the ssl_58 TensorBoard event files, read by
  workflow.py `SSL_LOGS`, scripts/ssl_collect.py, scripts/ssl_curves_collect.py and the S12
  collector report/supplement/ssl_families/collect.py.
- `archive/scaling_archived` (untracked, 1.4 GB): checkpoints of the February 2026 scaling runs.

The record of the pre-2026-10 passes is tracking/adding_experiments.md (section "Where results
go / legacy"); the rows below were reconstructed from the git history on 2026-10-13.

## Scripts, tests and configs at the archive root (moved under archive/scripts and archive/tests in module B of the 2026-10 cleanup)

| Path | Archived | From | Why / replaced by |
|------|----------|------|-------------------|
| workflow_old.py, zarr_to_memmap_old.py | 2025-12-22 70fe593 | repo root, scripts/ | first workflow and memmap writer; replaced by workflow.py and the v3 writers |
| train.py, evaluate.py | 2026-02-03 475ab22 | smrt_foundation/ | single-script trainer and evaluator from before per-experiment configs |
| validate_memmap.py, zarr_to_memmap.py | 2026-02-17 1d94759 | scripts/ | pre-instanceNorm memmap writer and its check |
| memmap_epoch.py, train_run_0.py, train_run_1.py | 2026-02-24 a3f976f | scripts/ | epoch benchmark and the two run wrappers of the Gefion move |
| direct_cpg_train.py, direct_cpg_2.py | 2026-03-02 ac788c7 | scripts/direct_cpg_train.py | direct CpG classifier prototypes (both copies descend from the same file) |
| make_legacy_labeled_dataset.py, legacy_dataset_script_unmodified.py | 2026-03-17 3f49e57, 2026-03-20 7bccc22 | added here | the parquet-based LegacyMethylDataset builder and the untouched original it was checked against |
| train_supervised_legacy.py, zarr_to_methyl_memmap.py | 2026-03-24 65b4455 | scripts/ | first supervised trainer and the first CpG window writer (replaced by _v2, then _v3) |
| configs/ssl.yaml | 2026-04-07 bfa0ca2 | configs/ | shared SSL config; per-experiment config.yaml since |
| ntxent_max_negatives.py | 2026-04-18 a8524da | smrt_foundation/loss.py | NT-Xent variant cut from loss.py (SimCLR line, tracking/ssl_lineage.md) |
| probe_ssl58_batch_shape.py, profile_ssl51_compute_bound.py, profile_ssl51_compute_grid.py, profile_ssl51_dataloader_grid.py | 2026-08-14 ad9380a | scripts/ | ssl_51 / ssl_58 throughput profiling on Gefion |
| ds_grid_v2.py, train_ssl.py, train_supervised.py, ft_grid.sh, reprobe_grid.sh, configs/supervised.yaml | 2026-08-25 5333c06 | scripts/, configs/ | Gefion sbatch flow (tracking/ft_pipeline_cookbook.md); replaced by gwf targets and scripts/finetune.py. supervised.yaml is still read by the archived analysis/eda scripts |
| test_legacy_vs_new_pipeline.py, test_ssl_21_train.py | 2026-08-25 369d471 | tests/ | tests of the parquet pipeline and of ssl_21 |

## Experiments (archive/experiments/<name>)

Configs, train.py wrappers and READMEs are tracked; checkpoints, logs and csv files are
untracked and stay on disk beside them. The SSL lineage is narrated in tracking/ssl_lineage.md.

| Names | Archived | Why |
|-------|----------|-----|
| supervised_16_log1p, supervised_17_fwd_kin_only, supervised_18_clean_shards, supervised_19_activation_cmp | 2026-03-23 169bc51 | early supervised ablations on the first stores |
| supervised_19_clean_long | 2026-03-24 2d7a0e9 | showed the new labelled memmap writer reproduced the legacy results |
| profile_io, profile_io_multigpu, supervised_13, supervised_14, supervised_single_gpu_fp16 | 2026-03-24 65b4455 | I/O profiling and the first supervised runs |
| ssl_21_pretrain, ssl_23_pretrain_smoke, ssl_23_shortctx, ssl_24_autoencoder, ssl_25_cpg_autoencoder, ssl_26_cpg_contrastive, ssl_29_large_pretrain, ssl_30_smallrf_autoencoder | 2026-08-14 ad9380a | wav2vec-style, contrastive and first autoencoder pretraining; the family comparison in tracking/ssl_lineage.md |
| ssl_50_simclr_pilot, ssl_51_simclr_grid_r1, ssl_52_simclr_grid_r1.1_gradclip, ssl_53_simclr_grid_r2_step, ssl_54_simclr_grid_yoran, ssl_55_simclr_grid_lnhead, ssl_56_simclr_neighbor_invariance, ssl_57_inputmask_grid_lnhead | 2026-08-14 ad9380a | the SimCLR line (collapse, projection-head runaway; negative_results 2026-04-27) and the input-mask grid |
| ssl_59_mae, ssl_60_ctx1024_grid, ssl_61_dual_sample, ssl_62_da1 | 2026-08-14 ad9380a | MAE variant, context grid, dual-sample batches, da1 corpus; none beat ssl_58 on the probe |
| profile_ssl51_compute_bound, profile_ssl51_dataloader_grid | 2026-08-14 ad9380a | throughput profiling of ssl_51 |
| supervised_15_legacy, supervised_20_full_v2, supervised_22_finetune, supervised_27_finetune_ae, supervised_28_baseline_control, supervised_31_baseline_clean, supervised_32_no_transformer, supervised_33_data_scaling, supervised_34_data_scaling_pretrained, supervised_35_data_scaling_ob007, supervised_36_pretrained_matched_schedule, supervised_37_ob007_matched_schedule, supervised_38_ob007_gradual_unfreeze, supervised_39_baseline_40eval, supervised_40_baseline_v2, supervised_41_baseline_epoch_cap, supervised_42_ob007_matched_epoch_cap, supervised_43_ob007_gradual_epoch_cap, supervised_44_ob007_gradual_scaled_bs, supervised_45_ob007_gradual_small_bs, supervised_46_ob007_matched_scaled_bs, supervised_47_baseline_ds_grid, supervised_48_simclr_r2_d256_L8, supervised_49_simclr_r2_d256_L8_persize, supervised_50_finetune_grid_v2, supervised_51_baseline_size_grid, supervised_51_finetune_ssl58_grid, supervised_52_tissue, supervised_55_d768_ft | 2026-08-14 ad9380a | Gefion-era supervised baselines, data-scaling and fine-tune grids on the old stores (sbatch via run.sh); replaced by the gwf fine-tune arms in workflow.py FINETUNE_EXPERIMENTS and scripts/finetune.py |

## analysis/ (archive/analysis/<name>), module F of the 2026-10 cleanup, moved 2026-10-13

Every folder below reads the defective v2 store or an arm the manuscript does not use, and no
gwf target, report item or live script names it (checked 2026-10-13). "Content" is the last
commit that changed the folder's files; the 2026-09-07 rename of report/ to analysis/ is not
counted. Outputs on disk (png, svg, parquet, html) moved with the folder.

| Path | Content | Why / replaced by |
|------|---------|-------------------|
| 5mc_auroc_scaling | 2026-08-31 | AUROC against train size on the v2 store (supervised_53 runs); replaced by report/5mc_ladder (fig 1c) |
| 5mc_finetune_feature_drift | 2026-08-31 | drift of fine-tuned encoder features on the v2 store; nearest live counterpart analysis/5mc_readout_ladder |
| 5mc_grid_gap | 2026-09-07 | paired lift on the old-store grid; replaced by report/5mc_lift (fig 2) |
| 5mc_latent_pca | 2026-09-19 | readout PCA on the v2 store; replaced by analysis/5mc_latent_pca_v3 and report/supplement/readout_pca (S7) |
| 5mc_lown_frozen_probe | 2026-08-31 | low-n frozen anchor on the v2 store (finetune_lown_frozen arm); replaced by finetune_frozen_full_cpgv3 and analysis/5mc_readout_ladder |
| 5mc_lown_recipe_trajectories | 2026-09-07 | low-n training trajectories of the recipe grid on the v2 store; replaced by report/supplement/readout_stability (S3) |
| 5mc_lown_trajectories | 2026-08-31 | low-n trajectories, early-stopping lottery (log 2026-09-01); replaced by S3 on the cpgv3 curves |
| 5mc_model_size_scaling | 2026-09-10 | width scaling on the v2 store; replaced by fig 1c and fig 2d |
| 5mc_stable_joint_eval | 2026-09-10 | stable-arm evaluation on the v2 store; replaced by fig 1c and fig 2 |
| d768_reprobe_curve | 2026-08-27 | d768 probe curve on the v2 windows; replaced by data/02_analysis/ssl_probe_curves.parquet, S4 and S11 |
| ssl_input_example | 2026-09-19 | input example for the talk slides; its only consumer was report/slides (archived in module G) |
| m6a_grid_gap | 2026-09-08 | m6A lift on the m6a_grid_2_2 arm; replaced by report/m6a_label_efficiency (fig 3) |
| m6a_model_size_scaling | 2026-09-10 | m6A width scaling on the grid arm; replaced by fig 3 |
| m6a_pilot_gap | 2026-09-07 | m6A pilot lift; replaced by fig 3 |
| m6a_stable_joint_eval | 2026-09-10 | m6A stable-arm evaluation; replaced by fig 3 |
| 5mc_aggregation_assumptions | 2026-09-11 | site-level aggregation assumptions; aggregation dropped from the manuscript 2026-09-11 (methodology) |
| 5mc_aggregation_theory | 2026-09-11 | site-level aggregation theory, same decision |
| 5mc_confidence_histogram | 2026-08-31 | logit histograms on the v2 store; 853 MB of html dumps on disk, no consumer |
| 5mc_pca_raw_vs_readout_ssl64 | 2026-09-28 | PCA of ssl_64 readouts; ssl_64 is out of the report (decided 2026-10-07) |
| eda | 2026-03-02 to 2026-08-25 | 23 EDA folders of the plot.sh era on the legacy stores; read archive/configs/supervised.yaml |
| eval | 2026-04-09 to 2026-08-11 | 15 evaluation folders of the ob007 era |
| finetune_analysis | 2026-08-11 to 2026-09-04 | supervised_53 / 54 result tables (csv, html) |
| ft_ablations | 2026-05-22 | supervised_54 ablation notes |
| linear | 2026-03-26 | linear baselines on the v2 store; replaced by analysis/5mc_raw_logistic (v2) and 5mc_readout_ladder (v3) |
| m6a_center_class_density | 2026-08-31 | m6A dataset characterisation; results in the experiment log, no consumer |
| m6a_ipd_floor_crosscell | 2026-08-26 | IPD floor across m6A cells; the manuscript floor is analysis/m6a_ipd_floor |
| m6a_kinetics_context_gap | 2026-08-26 | m6A kinetics context gap; experiment log only |
| m6a_reference_line | 2026-08-27 | fibertools reference line; replaced by analysis/m6a_pilot_vs_floor |
| m6a_reference_scores_dist | 2026-08-27 | distribution of fibertools reference scores; experiment log only |
| m6a_reference_trainsets | 2026-08-31 | reference trainset comparison; experiment log only |
| m6a_sequence_shortcut | 2026-08-26 | sequence shortcut check on m6A; experiment log only |
| muenster | never committed before 2026-10-13 | atlas.zarr pilot; its dist/plot.py was hidden by the template `dist/` rule of .gitignore until module J rewrote the file; first committed from archive/ |
| probe_tissue_yoran | 2026-05-07 | tissue probe, negative result 2026-05-07; docstring cites the stale module path report.probe_tissue_yoran |
| training_dynamics | 2026-05-01 | ssl_57 zstd attractor plots, plot.sh era |

The three loose notes that sat in analysis/ (report_v1.md, rep_arch.md, finetuning.jpg; June
and July 2026, untracked) moved to tracking/notes_2026-06/.

## Experiments, module D6 of the 2026-10 cleanup: ssl_58 runs the report does not use (moved 2026-10-13)

From scripts/experiments/ssl_58_autoencoder_grid/ to archive/experiments/ssl_58_autoencoder_grid/.
Kept in place: the four `size_*_long` runs (the report's encoders), size_d1024_L8 and
size_d1024_L8_long (table ST2), size_d768_L8_long_gdk (SSL_EXPERIMENTS), README.md and
_shared_train.py. No config, workflow constant or report script names the twelve below; their
train.py wrappers import the sibling _shared_train.py and cannot run from here unchanged.
Their TensorBoard event directories stay in archive/training_logs/ssl (never moved); the four
ctx512 short runs feed supplement item S12 through those logs (report/supplement/ssl_families).

| Path | Content | Checkpoints on disk | Why / replaced by |
|------|---------|---------------------|-------------------|
| size_d128_L4, size_d256_L8, size_d512_L8, size_d768_L8 | 2026-05-05 | 103 each (0.2 to 18 GB) | first pass of the ctx=512 masked-autoencoder grid (total_steps = schedule_steps = 1M); superseded by the `_long` siblings with the same schedule and a longer loop. Event logs `58_autoencoder_grid_<arch>` are S12 inputs |
| size_d128_L4_ctx4096, size_d256_L8_ctx4096, size_d512_L8_ctx4096, size_d768_L8_ctx4096 | 2026-05-06 | 203 each (0.4 to 39 GB) | ctx=4096 variant (attention horizon at the native read length); left out of the report and of S12 |
| size_d768_L8_finished_cosine | 2026-05-08 | 38 (7.5 GB) | d768 with a cosine that finishes inside a 48 h walltime; asked whether the d768 plateau was capacity or schedule; superseded by size_d768_L8_long on GenomeDK |
| size_d768_L8_h200 | 2026-05-08 | 1 (0.3 GB) | single-node 4xH200 rerun, GenomeDK bring-up (job 37890295) |
| size_d768_L8_h200_2node | 2026-05-08 | 0 (submit.sh only) | two-node H200 infrastructure test for the sysadmins; the only multi-node sbatch example (templates.py docstring) |
| size_d768_L8_h200_gefion | 2026-05-08 | 3 (1.1 GB) | Gefion reproduction of the h200 workload to isolate the apply_input_mask IndexError |

## Top-level strays, module H of the 2026-10 cleanup (moved 2026-10-13)

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| scripts/run.sh, scripts/test.sh, scripts/plot.sh | repo root | the Gefion and early-GenomeDK sbatch launchers for experiments, tests and the eda plots; replaced by gwf targets (workflow.py), `.venv` pytest and the analysis / report targets. run.sh still launches an archived experiment (`bash archive/scripts/run.sh archive/experiments/<dir>`) and calls scripts/stage_ssl_to_tmpdir.sh, which stays live for templates.py |
| notebooks/ (13 notebooks, November 2025 to August 2026) | notebooks/ | prototyping: smrt2vec v0.5 to v0.9, bam_to_zarr, da1 exploration, labelled dataset testing, memmap integrity, transformers, 6ma; everything they prototyped lives in scripts/ and smrt_foundation/ |
| scratch/gwf_gate/ (9 files, 39 MB) | scratch/ | target-state dumps of the 2026-09-10 gwf gate (83f8edd): the DAG before and after the stable_joint, report and collect_all targets were registered |
| scripts/reprobe_d768_tail.sh | scratch/ | one-off sbatch tail reprobe of the d768 encoder (August to September 2026); its four .out logs are untracked and stay in scratch/ |
| models/smrt2vec_8epoch.pt (untracked, 10 MB) | models/ | the February 2026 smrt2vec checkpoint; nothing loads it. models/ and output/ held only .gitkeep files and are gone |

Removed, not archived (history keeps them): scratch/plot_smoke/out/auroc_vs_model_size.png and
logits_n2000.png, two force-added smoke renders. scratch/ remains the smoke area:
ft_smoke/ (tests/test_predict_eval.py reads its checkpoint) and m6a_ft_smoke/smoke_config.yaml.

## report/, module G of the 2026-10 cleanup (moved 2026-10-13)

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| report/slides/ (14 figure scripts with their renders) | report/slides/ | talk figures of 2026-09-17 to 09-19, drawn on the old-store arms (finetune_stable_joint, finetune_frozen_full, analysis/5mc_ipd_floor) and never registered as report items; byte-identical to archive/report_v2/slides. Kept for the defense slides of 2026-10-22: a corrected-store version needs SERIES pointed at the `_cpgv3` arms and the floor at analysis/5mc_ipd_floor_v3 |
| report_v2/ (41 tracked files, 18 MB with renders) | report_v2/ | the old-store render of 2026-09-28 (2d7f812), kept as the record of the v2-store numbers that negative_results 2026-09-29 compares against. Holds items report/ no longer has (5mc_label_efficiency, capacity_scaling, evaluation_contract.md, methods_facts.md, results_numbers.md) and the tracked copy of the Fig 1A schematic smrt_autoencoder.drawio. Three docstrings in report/ (5mc_ladder/plot.py, endpoints/make_tables.py, supplement/readout_stability/plot.py) say "report_v2/" until module K1 rewrites them |

Removed, not archived: report/smrt-foundation-manuscript.txt, the 2026-10-05 manuscript draft
(tracked only in ceed1de); its copy is tracking/drafts/2026-10-05_manuscript.txt, beside the
rest of the untracked manuscript record.

## workflow.py, modules C3 / C4 and the D1 amendment of the 2026-10 cleanup (2026-10-16)

The DAG no longer builds or reruns anything on the v1 or v2 stores. Thirty-five targets were
retired; their exact gwf specs are in archive/retired_targets_2026-10-16.md (copied from the
target dump taken before the edit). The stores themselves stay on disk as frozen artifacts:
completed targets read them as plain file inputs, nothing can rebuild them.

| What | Retired | Still on disk, read by |
|------|---------|------------------------|
| CONFIG entries da1, ob007, yoran (old zarr and memmaps, filter_qual, fwdrev, pair-val v1), cpg_pos / cpg_neg `memmap` (v2) and `memmap_fwdrev`, cpg_*_subset, m6a_2_2_cell2, m6a_revio, CONFIG['stats'] | 2026-10-16 | yoran_raw.memmap: S6, the strand-view anchor, dataset_inventory, the ssl_58 configs. cpg_*_v2: the completed old-store arms, the strand-view anchor. ssl_pair_val_ob007_v1 / yoran_v1: the ssl_58 configs. The rest: nothing (deletion candidates, cleanup plan module M) |
| Variant tables: SSL `memmap`, `memmap_raw`, `memmap_filter_qual`, `memmap_fwdrev`; CpG `memmap`, `memmap_fwdrev`; the `_validation` branch; the v1 and fwdrev pair-val rows | 2026-10-16 | |
| templates: memmap_conversion, memmap_fwdrev_conversion, memmap_cpg_conversion, memmap_cpg_fwdrev_conversion, validate_memmap, inject_norm_stats, VALIDATE; reprobe lost its diagnostic out_csv / extra_inputs parameters | 2026-10-16 | |
| SMOKE block (stats_test, zarr_to_memmap_test, validate_memmap_test) and PARTITION RE-CHECK (partition_reprobe_test_1; its directory moves to archive/experiments/ in the next step) | 2026-10-16 | |
| The four reprobe_size_*_long targets: the ssl_58 probe curves are frozen artifacts (workflow.py FROZEN_PROBES, six csv files checked at import); any new encoder gets a reprobe on the v3 windows (REPROBE_DATA) | 2026-10-16 | probe_history_val1.csv of the four _long runs: 1,296 completed ssl_58_best fine-tune targets, ST2, S4 |

## smrt_foundation/model.py, retired classes (moved 2026-11-02)

Fifteen definitions left smrt_foundation/model.py (1551 lines, 33 definitions at 68c7d96) for
archive/smrt_foundation/model_retired.py, copied verbatim with their section comments; the live
module kept 18 definitions in 657 lines as a pure deletion of 894 lines against 68c7d96; a clarity pass
the same day (4-space indentation throughout, docstrings corrected, the shared head and centre-latent
helpers, the unused max_len / pad_val parameters dropped, no key or seeded-initialisation change,
gate: identical keys, weights and eval / train outputs against 68c7d96 for the ten live constructions)
leaves it at 463 lines; the retired module's two TransformerBlock calls lost max_len with it. Gate
run before the move was recorded: every kept and moved definition identical to its source text,
seeded state dicts and forwards of the nine live model classes unchanged, every
`from smrt_foundation.model import` name in live code resolves (33 names over 189 files), the six
model-importing test files green (120 passed) plus the moved test (11 passed). Nothing live
constructs a retired class: scripts/finetune.py builds DirectClassifierSmallRF or
DirectClassifierMidLayer, scripts/ft_eval.py SmrtEncoder / SmrtEncoderSmallRF, the ssl_58 and
ssl_64 trainers SmrtAutoencoderSmallRF, scripts/ds_grid_v3.py the F-series classifiers. The
retired file imports its building blocks (SmrtEncoder, SmrtEncoderSmallRF, SmrtEmbedding,
PositionalEncoding, TransformerBlock, ResBlock, CNN, SmrtDecoder) from the live module and is not
maintained with it; the archived experiments' train.py files still name smrt_foundation.model and
run only from a checkout of their retiring commit. Family numbers are those of tracking/ssl_lineage.md.

| Class | Lineage (archived experiments) | Why retired |
|-------|--------------------------------|-------------|
| Smrt2Vec | the smrt2vec notebooks and the first trainer (archive/train_ssl.py, train_run_0.py, train_run_1.py); imported by ssl_56 | latent-level masking after the CNN leaks the masked values through the 107-base receptive field; replaced by input masking from ssl_21 |
| Smrt2VecInputMask | family 1: ssl_21, ssl_23, ssl_26 | contrastive masked prediction (AgInfoNCE); probe 0.56 to 0.59, flat or declining, no transfer |
| Smrt2VecInputMaskToken | none; written beside ssl_21, never run | mask-token variant of Smrt2VecInputMask |
| Smrt2VecInputMaskLN, Smrt2VecInputMaskLNSmallRF | family 6: ssl_57 (v5 = the small-RF stem); imported by ssl_59, ssl_60, ssl_62 | the LN projection head on the input-masked predictor; probe flat after about 150k steps |
| MLPProjectionHead, _masked_mean_pool, SimCLRSmrt | family 4: ssl_50 to ssl_54; archive/profile_ssl51_*.py | SimCLR over two augmented views (NTXent in loss.py); collapse and projection-head runaway (negative_results 2026-04-27) |
| MLPProjectionHeadLN, SimCLRSmrtLN | ssl_55 (the LN fix of the head); family 5: ssl_56 neighbour invariance | no positive transfer; all four ssl_56 gaps decline |
| SmrtAutoencoderMAE | family 8: ssl_59 d512 | sparse-encoder MAE (75 percent of latents dropped); below its own random encoder for the whole run |
| DirectClassifierNoTransformer | supervised_32_no_transformer; archive/analysis/eval/supervised/exp31/infer.py | CNN-only capacity ablation of the supervised baseline; state dict not interchangeable with DirectClassifier |
| CNNTissue, SmrtEncoderTissue, TissueClassifier | supervised_52_tissue | six-channel tissue classifier (ctx 2048, 32x stem, multiclass head); not encoder-compatible with the SSL or CpG models by design |

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| tests/test_autoencoder_mae.py | tests/ | unit tests of SmrtAutoencoderMAE; moved with the class and now imports it from archive/smrt_foundation/model_retired.py (11 passed on the day of the move); the live counterpart stays tests/test_autoencoder.py |

## 2026-11 compute-layer redesign (moved 2026-11-19)

The fine-tuning and evaluation layer was rebuilt around one registry (smrt_foundation/config.py), one
target per run and the 2n protocol, and every fine-tune result is regenerated on the ssl_64 encoders.
What trained, scored, collected or drew the results of the first report left the live tree in one
commit, together with everything that read the stores or encoders of the damaged generation. A committed
test (tests/test_no_legacy_references.py) keeps their names out of the live tree. Run outputs that are
not tracked (checkpoints, csv, parquet, renders) moved with their directories. Old to new paths:
`scripts/experiments/<name>` to `archive/experiments/<name>`, everything else to `archive/<same path>`.

### Experiments (archive/experiments/)

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| ssl_58_autoencoder_grid/{size_d128_L4_long, size_d256_L8_long, size_d512_L8_long, size_d768_L8_long, size_d768_L8_long_gdk, size_d1024_L8, size_d1024_L8_long}, README.md, _shared_train.py | scripts/experiments/ssl_58_autoencoder_grid/ | the encoders of the first report, pretrained on the first build of the corpus (reverse view sliced at unmirrored coordinates); replaced by ssl_64_autoencoder_indexed, the same recipe on yoran_raw_v3.memmap. Beside the short runs of the grid archived 2026-10-13 |
| ssl_64_pilots/{pilot_d768_ddp4, pilot_d768_stage3000_1gpu, pilot_d128_ddp4} | scripts/experiments/ssl_64_autoencoder_indexed/ | throughput pilots of 2026-09-21 on the first build of the store; their numbers set the production configs |
| finetune_example, finetune_frozen_full, finetune_stable_joint, finetune_lown_frozen, finetune_lown_sane_lr, m6a_grid_2_2 | scripts/experiments/ | arms on the first CpG windows or with early stopping; superseded twice |
| finetune_recipe_grid | scripts/experiments/ | the recipe grid at 5k labels (1,605 targets, 337 GB of checkpoints); the stable recipe it selected is a stated constant, config.STABLE |
| finetune_frozen_full_cpgv3, finetune_stable_joint_cpgv3, m6a_frozen_full, m6a_stable_joint | scripts/experiments/ | the four arms of the first report (earlier encoders, selection on 1M val2 rows); replaced by cpg_frozen, cpg_finetune, m6a_frozen, m6a_finetune of the registry |
| finetune_scratch_search_cpgv3, finetune_scratch_tuned_cpgv3 | scripts/experiments/ | the from-scratch recipe search and its confirmation under the first protocol; replaced by cpg_scratch_search and cpg_scratch_tuned |
| supervised_53_finetune_revamp, supervised_54_d768_lr_recipe | scripts/experiments/ | unregistered leftovers of the read-out variants and the d768 rate search |

### Scripts and package

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| scripts/ft_eval.py, scripts/predict.py | scripts/ | the reprobe, the val3 evaluator and the prediction dumps; a run now scores itself (smrt_foundation/scoring.py) and scripts/score.py scores a saved checkpoint again |
| scripts/grid_collect.py, scripts/ft_collect.py, scripts/pred_collect.py | scripts/ | per-experiment collection and joins; replaced by scripts/collect.py, four scans of the run tables |
| scripts/utils/load_classifier.py | scripts/utils/ | folded into scoring.load_checkpoint (one checkpoint format) |
| scripts/utils/select_best_ssl_checkpoint.py | scripts/utils/ | the milestone rule; replaced by smrt_foundation/selection.py and scripts/encoder_oracle.py |
| scripts/utils/recipe_grid.py | scripts/utils/ | recipe naming and the axis product; now config.SearchGrid and config.recipe_of |
| scripts/ds_grid.py, scripts/ds_grid_v3.py | scripts/ | the Gefion launchers of the supervised grids |
| scripts/zarr_to_methyl_memmap_v2.py, scripts/zarr_to_memmap_instanceNorm.py | scripts/ | the writers of the damaged stores (defects A and C of tracking/indexing_bug_v3.md); replaced by zarr_to_methyl_memmap_v3.py and zarr_to_memmap_v3.py |
| scripts/zarr_to_memmap_fwdrev.py, scripts/zarr_to_methyl_memmap_fwdrev.py | scripts/ | two-strand writers whose stores were never built |
| smrt_foundation/probe.py | smrt_foundation/ | SingleIdxProbe, no importer |
| smrt_foundation/model_retired.py (last section) | smrt_foundation/model.py | DirectClassifierMidLayer, DirectClassifierWithDecoder, DirectClassifierBigHead and _encoder_cls: read-out variants with no builder once the launchers left |
| smrt_foundation/dataset_retired.py | smrt_foundation/dataset.py | BalancedChunkedSampler (its test was its only importer) and LegacyMethylDataset (no importer) |

### Tests (archive/tests/)

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| test_finetune_revamp.py, test_recipe_grid.py, test_predict_eval.py, test_pred_collect.py | tests/ | pinned to the replaced trainer, evaluator and collectors; replaced by test_config, test_chunks, test_training, test_selection, test_scoring, test_tables, test_run and test_scripts_smoke. The encoder read-out tests of test_finetune_revamp.py continue in tests/test_model.py |
| test_report_registry.py | tests/ | the registry test of the first report tree; written again with the new report scripts |
| test_ds_grid_overrides.py, test_ds_grid_v3_lr_treatments.py, test_ds_grid_v3_planning.py | tests/ | the archived launchers |
| test_zarr_to_methyl_memmap_v2.py, test_zarr_to_memmap_fwdrev.py, test_zarr_to_methyl_memmap_fwdrev.py | tests/ | the archived writers; the v3 writers are covered by test_cpg_pipeline_fidelity.py and test_strand_views.py |
| test_legacy_leakage.py (and its .sentinel) | tests/ | read-level leakage check of the parquet train and test split of the first trainers |
| test_kinetics_distributions.py | tests/ | a by-hand comparison of forward and reverse kinetics distributions at CpG sites, from the first pipeline |
| test_balanced_chunked_sampler.py | tests/ | moved with its class |

### analysis/ (archive/analysis/)

| Path | What it was | Why / replaced by |
|------|-------------|-------------------|
| m6a_pilot_vs_floor | m6A classifiers against the centre-IPD floor and the reference CNN | read the first m6A arms and their dumps; the reference-CNN block continues as analysis/m6a_reference_cnn |
| 5mc_strand_view_alignment, strand_view_alignment | strand-view checks on the CpG windows and the pretraining segments, first build beside the rebuild | read the damaged stores and the first arms' dumps; the checks on the stores in use continue as analysis/5mc_strand_views |
| m6a_strand_view_alignment | strand-view checks on the m6A store, with the first arms' dumps by strand | the checks on the store continue as analysis/m6a_strand_views |
| 5mc_ipd_floor | the no-model IPD floor on the first CpG windows | replaced by analysis/5mc_ipd_floor_v3 |
| 5mc_budgeted_selection_pilot | four checkpoint rules at d768 and 1k labels | pilot of budgeted selection on the first arms; the 2n protocol is its outcome |
| 5mc_probe_label_budget | whether a probe on few labels reselects the recorded milestone | on the earlier encoders; every run now carries its own budgeted probe (ft_probe.parquet) |
| m6a_prob_saturation | ties in the stored probability column of the m6A dumps | the defect is closed: ranking metrics come from float64 logits |
| 5mc_recipe_grid_selection | selection of the stable recipe on the recipe grid | moved with the grid |
| 5mc_val2_val3_tracking | val3 against each run's own best val2 | early-stopping diagnosis on the first arms |
| 5mc_pca_raw_vs_readout, 5mc_latent_pca_v3, 5mc_readout_ladder, 5mc_readout_layer_sweep, 5mc_cpgv3_by_view, 5mc_forward_view_probe | PCA, linear read-out and by-view diagnostics of the earlier d768 encoder | read the earlier encoders; cited by tracking/how_it_was_done.md only |
| 5mc_raw_logistic, 5mc_window_pca | logistic regression and PCA on the raw window | on the first CpG windows; the logistic baseline is written again on the runs' partitions with the report |
| 5mc_frozen_lift_1k | renders of the frozen lift at 1k labels | outputs only; its script became a report item on 2026-10-14 |
| ft_walltime | wall time of the fine-tune jobs from slurm accounting | the first arms; a run now records its wall time (ft_runs.parquet) |
| m6a_confirmed_bracket | label-noise bracket of the m6A pilot | read the first m6A grid |
| ssl_input_view | one pretraining shard through the input pipeline of the earlier encoder | read the first build of the corpus |

### report/, report_polished/ and top level

| Path | Archived from | Why / replaced by |
|------|---------------|-------------------|
| report/{5mc_ladder, 5mc_lift, m6a_label_efficiency, datasets, endpoints, evaluation_contract, pretraining_runs, recipes, results_numbers, supplement}, report/MANIFEST.json | report/ | the figures, tables and manifest of the first report (Part A, 2026-10): earlier encoders, selection outside the label budget. The report scripts are written fresh for the 2n protocol; supplement/ssl_families (the family comparison, possible only on the first build) is not written again |
| report_polished/ | report_polished/ | the flat-style mirror of twelve supplement scripts, superseded with them |
| scratch/ (ft_smoke and m6a_ft_smoke configs, smoke outputs, backups, job logs) | scratch/ | smoke configs and leftovers of the replaced trainer; the smoke of the new layer is tests/test_scripts_smoke.py |
| profile_output.lprof | repo root | a line-profiler output |
| training_logs/ssl/58_autoencoder_grid_d768_L8_long_gdk, training_logs/ssl/64_pilot_* | training_logs/ssl/ | event files of the archived pretraining runs |
