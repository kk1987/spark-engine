#!/usr/bin/env bash
# Qwen4-35B-A3B for everyday use, in the foreground (a systemd service runs this): the front end on $SPARK_HOST:$SPARK_PORT
# owns the engine (qwen4_server.py --supervise, daily.py): it starts the engine on the first request, stops it after
# SPARK_IDLE_UNLOAD seconds without one (default 600; 0 = never), keeps the weights in the page cache while unloaded,
# refuses to load below SPARK_MIN_FREE_GIB of MemAvailable (default 34), and serves the chat / monitor web UI at /.
# Settings: $SPARK_ENV (default <repo>/spark.env) as for start-qwen4.sh, plus SPARK_HOST (default 127.0.0.1),
# SPARK_API_KEY (required unless the host is loopback), SPARK_SOCKET (default /tmp/spark-qwen4.sock) and QWEN4_VISION=1
# for pictures. Extra arguments go to
# qwen4_server.py (e.g. --preload, --no-prewarm, --idle-unload 1800).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ -d ${QWEN4_MODEL:-} ]] || { echo "QWEN4_MODEL (${QWEN4_MODEL:-unset}) is not a directory: set it in $SPARK_ENV" >&2; exit 1; }
[[ -x ${SPARK_BIN:-} ]] || { echo "SPARK_BIN (${SPARK_BIN:-unset}) is not an executable: build engine-rs or set it in $SPARK_ENV" >&2; exit 1; }
export SPARK_HOME SPARK_BIN QWEN4_MODEL
export QWEN4_SERVED_NAME=${QWEN4_SERVED_NAME:-qwen4-35b-a3b}
cd "$here"
exec "$py" "$here/qwen4_server.py" --supervise --socket "${SPARK_SOCKET:-/tmp/spark-qwen4.sock}" --model-dir "$QWEN4_MODEL" \
  --model-name "$QWEN4_SERVED_NAME" --host "${SPARK_HOST:-127.0.0.1}" --port "$SPARK_PORT" "$@"
