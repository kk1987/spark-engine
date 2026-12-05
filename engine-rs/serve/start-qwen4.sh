#!/usr/bin/env bash
# Qwen4-35B-A3B on one DGX Spark: engine `spark-engine qwen4-serve` + OpenAI-compatible front end on $SPARK_PORT.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
socket=/tmp/spark-qwen4.sock
export QWEN4_MODEL=${QWEN4_MODEL:-/d/ai-models/RadixArk/Qwen4-35B-A3B-NVFP4}
export QWEN4_DFLASH_MODEL=${QWEN4_DFLASH_MODEL:-/d/ai-models/RadixArk/Qwen4-35B-A3B-Dflash2}
export QWEN4_DFLASH_K=${QWEN4_DFLASH_K:-3}
export QWEN4_KV_TOKENS=${QWEN4_KV_TOKENS:-262144}
export QWEN4_SERVE_STORES=${QWEN4_SERVE_STORES:-1}
export QWEN4_DENSE_MODE=${QWEN4_DENSE_MODE:-mixed}
export QWEN4_SERVED_NAME=${QWEN4_SERVED_NAME:-qwen4-35b-a3b}

bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true
rm -f /tmp/spark-qwen4-engine.log
(
  export SPARK_PYTHON=$py; source "$SPARK_HOME/scripts/env.sh"
  exec "$SPARK_BIN" qwen4-serve "$QWEN4_MODEL" "$socket"
) > /tmp/spark-qwen4-engine.log 2>&1 &
echo $! > /tmp/spark-qwen4-engine.pid

limit=${QWEN4_MEMGUARD_GIB:-${QWEN_MEMGUARD_GIB:-8}}
if (( limit > 0 )); then
  (
    pid=$(cat /tmp/spark-qwen4-engine.pid)
    while kill -0 "$pid" 2> /dev/null; do
      a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
      if [[ -z $a ]] || (( a < limit )); then
        kill -9 "$pid" 2> /dev/null || true
        echo "$(date '+%F %T') MemAvailable ${a} GiB < ${limit}: stopping $pid" >> /tmp/spark-qwen4-memguard.log 2> /dev/null || true
        break
      fi
      sleep 0.5
    done
  ) > /dev/null 2>&1 &
  echo $! > /tmp/spark-qwen4-guard.pid
fi

ready=0
for _ in $(seq 300); do
  grep -q "ready in" /tmp/spark-qwen4-engine.log 2> /dev/null && { ready=1; break; }
  kill -0 "$(cat /tmp/spark-qwen4-engine.pid)" 2> /dev/null || { echo "engine exited:"; tail -10 /tmp/spark-qwen4-engine.log; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1; }
  sleep 1
done
[[ $ready == 1 ]] || { echo "engine startup timed out"; tail -10 /tmp/spark-qwen4-engine.log; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1; }

max_len=$(( QWEN4_KV_TOKENS / QWEN4_SERVE_STORES - 32 ))
nohup "$py" "$here/qwen4_server.py" --socket "$socket" --model-dir "$QWEN4_MODEL" --model-name "$QWEN4_SERVED_NAME" \
  --port "$SPARK_PORT" --max-model-len "$max_len" --vision off \
  > /tmp/spark-qwen4-front.log 2>&1 &
echo $! > /tmp/spark-qwen4-front.pid

for _ in $(seq 30); do
  curl -sf "http://127.0.0.1:$SPARK_PORT/health" > /dev/null 2>&1 && { echo "Qwen4-35B-A3B ready: http://127.0.0.1:$SPARK_PORT/v1"; exit 0; }
  sleep 1
done
echo "front end did not come up"; tail -10 /tmp/spark-qwen4-front.log; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1
