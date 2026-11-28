#!/bin/bash
set -euo pipefail
TASK_ROOT="$PWD"
mkdir -p results
on_exit() {
    status=$?
    if [[ $status != 0 ]]; then
        echo "Diagnostic failed (exit $status). Keeping this allocation for debugging for 900 s." >&2
        sleep 900
    fi
    exit "$status"
}
trap on_exit EXIT
export NANOCHAT_PACKED_ARCHIVE=gate-data.tar NANOCHAT_WANDB_MODE=disabled NANOCHAT_DISABLE_FA3=1
tar -xf source.tar
source nanochat-src/research/connections/runtime/packed_worker_env.sh
python -m scripts.connection_block_skip
# Plot separately so the numerical evaluation keeps the exact training environment.
if /opt/project/.venv/bin/python -c 'import matplotlib' >/dev/null 2>&1; then
    /opt/project/.venv/bin/python research/connections/depth/plot_block_skip.py ../results
else
    uv run --no-project --isolated --python /opt/project/.venv/bin/python --with matplotlib==3.10.1 \
        python research/connections/depth/plot_block_skip.py ../results
fi
