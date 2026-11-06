#!/bin/sh
set -eu
if [ "${1:-}" = "--inside" ]; then
    python -m pip install --no-cache-dir --target /tmp/checkdeps pytest==9.0.3
    exec python -m pytest -q -p no:cacheprovider /tests
fi
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
docker run --rm --read-only --cap-drop ALL --security-opt no-new-privileges:true \
    --cpus 0.5 --memory 512m --pids-limit 64 --tmpfs /tmp:rw,size=128m \
    --mount "type=bind,src=$project_dir/tests,dst=/tests,readonly" \
    --mount "type=bind,src=$project_dir/scripts,dst=/checks,readonly" \
    -e MODEL_PROVIDER=fake -e DATA_DIR=/tmp/test-import \
    -e PYTHONPATH=/tmp/checkdeps:/opt/character \
    life-experiment-character sh /checks/test-container.sh --inside
