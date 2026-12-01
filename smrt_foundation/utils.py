import os
import yaml

def parse_yaml(yaml_path):
        with open(yaml_path, 'r') as f:
            dict = yaml.safe_load(f)
        return dict 


def check_resume_compatible(resume_dir, config, arch_keys):
    """Refuse to resume if the stored architecture differs from current config.

    Reads `<resume_dir>/run_metadata.yaml` and compares each key in
    `arch_keys` between `config['smrt2vec']` (current) and the stored
    sidecar. Raises `RuntimeError` on missing sidecar or any arch
    mismatch. Emits a warning (not an error) on git-hash mismatch when
    the architecture itself matches.

    `arch_keys` differs per experiment family (contrastive vs masked vs
    MAE vs supervised), so each `_shared_train.py` passes its own tuple.
    """
    sidecar = os.path.join(resume_dir, 'run_metadata.yaml')
    if not os.path.exists(sidecar):
        raise RuntimeError(
            f"Resume target {resume_dir} has no run_metadata.yaml sidecar; "
            f"refusing to resume (cannot verify architecture match)."
        )
    with open(sidecar, 'r') as f:
        stored = yaml.safe_load(f)
    cur = config.get('smrt2vec', {})
    prev = stored.get('smrt2vec', {})
    for k in arch_keys:
        if cur.get(k) != prev.get(k):
            raise RuntimeError(
                f"Refusing to resume: smrt2vec.{k} differs "
                f"(stored={prev.get(k)}, current={cur.get(k)}). Architecture "
                f"must match for Accelerate state_dict to load."
            )
    if stored.get('git_hash') and config.get('git_hash') and stored['git_hash'] != config['git_hash']:
        print(
            f"[resume] WARNING: git hash differs "
            f"(stored={stored['git_hash'][:12]}, current={config['git_hash'][:12]}). "
            f"Architecture matches so resume will proceed."
        )
    return stored
