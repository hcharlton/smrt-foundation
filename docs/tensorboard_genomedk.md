# TensorBoard on GenomeDK

## Where logs live

Not in the experiment directory. `_shared_train.py` writes to `training_logs/` relative to the project root (CWD at training start, set by `run.sh`'s sbatch wrap):

```
<project_root>/training_logs/<experiment_type>/<experiment_name>/
```

Always launch TB from the project root.

Exceptions:

- Fine-tune combos (`scripts/finetune.py`) log to `<combo_out_dir>/training_logs/` instead.
- Gefion-era runs (everything before 2026-08-25 except the live gdk run) were moved to `archive/training_logs/`, same layout. `training_logs/` holds active runs only. Compare active vs archived in one TB:

```bash
tensorboard --logdir_spec active:training_logs/ssl,old:archive/training_logs/ssl --port 16006 --host 127.0.0.1
```

## One-time venv setup

TB 2.20 imports `pkg_resources`, which setuptools >= 81 dropped:

```bash
pip install 'setuptools<81'
```

## Launch (every session)

```bash
export NO_PROXY=localhost,127.0.0.1,::1
export no_proxy=localhost,127.0.0.1,::1

tmux new -s tb
tensorboard --logdir training_logs --port 16006 --host 127.0.0.1
```

VS Code auto-forwards 16006. Open `http://localhost:16006`.

No VS Code: tunnel from the laptop instead, then open the same URL.

```bash
ssh -N -L 16006:localhost:16006 <user>@login.genome.au.dk
```

Filter to one run by deepening `--logdir`:

```bash
tensorboard --logdir training_logs/ssl/58_autoencoder_grid_d768_L8_long_gdk --port 16006 --host 127.0.0.1
```

## Gotchas

- Drop `--bind_all`. It binds to `fe-open-01.ib.gdk:<port>`, which VS Code does not auto-forward.
- Skip the default port 6006. The login node is shared and someone else usually has it. With no `--port` at all, TB silently scans up from 6006 and lands wherever, so the tunnel misses it; pin the port.
- Without `NO_PROXY`, TB's internal gRPC data server gets 503'd through the cluster proxy (grpc routes its own localhost connection via `https_proxy`). TB 2.20 then falls back to the slow legacy loader, which works but crawls on many runs. `--load_fast true` makes the failure loud instead of silent.
- The tunnel target must be the front end running TB. `login.genome.au.dk` resolves to one IP (fe-open-01), so this normally just works; if the page will not connect, check which fe node each side landed on.
