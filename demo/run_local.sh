#!/usr/bin/env bash
# The demo without Docker: the same programs, all on this computer.
#     bash demo/run_local.sh              3 clients, 3 rounds, pq
#     bash demo/run_local.sh fl.rounds=5  extra settings
set -euo pipefail
cd "$(dirname "$0")/.."
CLIENTS=3 PORT=${DEMO_PORT:-18000}
WORK=$(mktemp -d)
export FLWR_TELEMETRY_ENABLED=0 FLWR_HOME="$WORK/flwr" OMP_NUM_THREADS=2
SETTINGS="data=dummy fl.rounds=3 pq=pq partition.num_clients=$CLIENTS $*"
mkdir -p "$FLWR_HOME"
sed "s/server:8000/127.0.0.1:$PORT/" demo/flower_config.toml > "$FLWR_HOME/config.toml"

PIDS=()
stop() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap stop EXIT

python demo/make_keys.py "$WORK/keys" pq "$CLIENTS"
DEMO_SETTINGS="$SETTINGS paths.signing_keys=$WORK/keys/server" \
    flower-superlink --insecure --port "$PORT" --disable-runtime-dependency-installation > "$WORK/server.log" 2>&1 &
PIDS+=($!)
for ((k = 0; k < CLIENTS; k++)); do
    DEMO_SETTINGS="$SETTINGS paths.signing_keys=$WORK/keys/client$k" \
        flower-supernode --insecure --superlink "127.0.0.1:$PORT" --port $((PORT + 1 + k)) \
        --node-config "partition-id=$k" > "$WORK/client$k.log" 2>&1 &
    PIDS+=($!)
done
for _ in $(seq 60); do (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && break; sleep 1; done
timeout 300 flwr run demo demo --stream 2>&1 | tee "$WORK/run.log" || true
if ! grep -q "=== demo finished ===" "$WORK/run.log"; then
    tail -n 30 "$WORK"/server.log "$WORK"/client*.log
    exit 1
fi
