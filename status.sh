#!/usr/bin/env bash
# Short gwf status. `gwf status` prints one line per target (18,000+ with one
# target per fine-tuning run) and its `-f` format has no config default (gwf 2.1.1
# plugins/status.py hardcodes "default"; `gwf config` only knows backend /
# no_color / use_spec_hashes / clean_logs), hence this wrapper.
#
#   bash status.sh                 # per-group state counts, then every failed / running target
#   bash status.sh cpg_finetune    # the same for one group
#   bash status.sh -g finetune -s shouldrun   # anything else passes straight through to gwf status
#
# Needs the gwf env: `conda activate smrt-foundation` first. Full listing is
# still `gwf status` (or `gwf status -g <group>`, or a name glob such as
# `gwf status 'ft_cpg_finetune_d768_L8_*'`).
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v gwf >/dev/null 2>&1; then
    echo "gwf not on PATH: run 'conda activate smrt-foundation' first" >&2
    exit 1
fi

case "${1:-}" in
    "")
        gwf status -f grouped
        echo
        gwf status -s failed -s running
        ;;
    -*)
        gwf status "$@"
        ;;
    *)
        gwf status -g "$1" -f grouped
        echo
        gwf status -g "$1" -s failed -s running
        ;;
esac
