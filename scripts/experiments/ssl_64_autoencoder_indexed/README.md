# ssl_64_autoencoder_indexed

The autoencoder grid of the first encoders pretrained again on the fixed pretraining store
(scripts/readme.md, defects B and C). `_shared_train.py` is a copy of the earlier
grid's `_shared_train.py` at commit c5471fe (copied 2026-09-21), so the harness version is frozen for this
grid; every `*/train.py` imports it from this directory. The loop is unchanged; the module docstring was
rewritten 2026-09-23 to describe the loop as it is, and `ssl_dataset` became a required config key
2026-11-19 (every config here sets it).

Pilots first (Phase 3a, before any 96 h allocation), all reading the first build of the store
because throughput does not depend on the store's correctness (their directories are in
archive/experiments/ssl_64_pilots, git tag archive-part-a):

- `pilot_d768_ddp4`: 4 ranks on one H200 node, 200 staged shards with 48 streams, 2.5 h. NCCL init,
  staging throughput, it/s (pass: about 3x the single-GPU 4.78), jobinfo at the end.
- `pilot_d768_stage3000_1gpu`: 1 rank, 3,000 staged shards (about 34 min of copying), 3 h. Whether the
  copy counts toward GenomeDK's 75 percent-after-two-hours cancellation.
- `pilot_d128_ddp4`: 4 ranks, batch 1024 per rank, 2 h. Whether the smallest width is dataloader-bound.

Production (Phase 3, configs written 2026-09-22 from the pilots' numbers): `size_d128_L4`, `size_d256_L8`,
`size_d512_L8`, `size_d768_L8`, each the earlier grid's long recipe with `ssl_dataset: yoran_raw_v3.memmap`, one
H200 node (`num_processes 4`, per-rank batch = the earlier global / 4), `total_steps` = the earlier run's last milestone
(2.40M / 4.39M / 5.23M / 5.70M) so the run ends at its counterpart's step, walltime caps 60 / 120 / 144 /
168 h, and the same seeded random 8,197-shard subset staged per allocation (`stage` block; the list lands in
`<size dir>/staged_shards.txt`, written by the template, which aborts a resume on a different list). Probe on
`cpg_*_v3` train / val1, pair-val off. gwf targets `ssl_64_size_<name>` (group `ssl`), two at a time, one per
node: d768 + d512, then d256 + d128. Log row 2026-09-22 (pending), methodology 2026-09-22.
