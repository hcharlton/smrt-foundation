# ssl_64_autoencoder_indexed

The ssl_58 autoencoder grid pretrained again on the fixed pretraining store (docs/indexing_bug_v3.md,
defects B and C; fix plan Phase 3). `_shared_train.py` is a verbatim copy of
`scripts/experiments/ssl_58_autoencoder_grid/_shared_train.py` at commit c5471fe (copied 2026-09-21), so
the harness version is frozen for this grid; every `*/train.py` imports it from this directory.

Pilots first (Phase 3a, before any 96 h allocation), all reading the OLD store `yoran_raw.memmap`
because throughput does not depend on the store's correctness:

- `pilot_d768_ddp4`: 4 ranks on one H200 node, 200 staged shards with 48 streams, 2.5 h. NCCL init,
  staging throughput, it/s (pass: about 3x the single-GPU 4.78), jobinfo at the end.
- `pilot_d768_stage3000_1gpu`: 1 rank, 3,000 staged shards (about 34 min of copying), 3 h. Whether the
  copy counts toward GenomeDK's 75 percent-after-two-hours cancellation.
- `pilot_d128_ddp4`: 4 ranks, batch 1024 per rank, 2 h. Whether the smallest width is dataloader-bound.

The production `size_d128_L4`, `size_d256_L8`, `size_d512_L8` and `size_d768_L8` configs follow from
the pilot's numbers (staging strategy, num_processes, walltime per width) and point `ssl_dataset` at
`yoran_raw_v3.memmap`.
