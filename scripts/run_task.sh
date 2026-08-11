#!/usr/bin/env bash
# Run one task end to end against Docker and print its reward.
#
#   scripts/run_task.sh task [oracle|nop]
#
# The two phases are kept apart the way a real evaluation harness keeps them:
# the solver runs in a container that has only the task environment mounted, and
# tests/ is copied in afterwards, so nothing under tests/ -- the ground truth
# included -- is reachable while the solver is running.
#
#   oracle   run solution/solve.sh, then grade   -> expects reward 1
#   nop      grade without running anything      -> expects reward 0
set -euo pipefail

TASK="${1:-task}"
MODE="${2:-oracle}"
TASK="${TASK%/}"
NAME="debias-preference-judgments"
IMAGE="agent-eval/${NAME}:local"
CONTAINER="pg-${NAME}-$$"

[ -d "$TASK/environment" ] || { echo "no environment/ under $TASK" >&2; exit 2; }

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "==> building $IMAGE"
docker build -q -t "$IMAGE" "$TASK/environment" >/dev/null

echo "==> starting container ($MODE)"
docker run -d --name "$CONTAINER" --cpus 2 --memory 4g "$IMAGE" sleep infinity >/dev/null

if [ "$MODE" = "oracle" ]; then
  echo "==> solver phase (tests/ not present)"
  docker cp "$TASK/solution/." "$CONTAINER:/solution" >/dev/null
  docker exec "$CONTAINER" bash /solution/solve.sh
fi

echo "==> verifier phase"
docker cp "$TASK/tests/." "$CONTAINER:/tests" >/dev/null
docker exec "$CONTAINER" bash /tests/test.sh

REWARD="$(docker exec "$CONTAINER" cat /logs/verifier/reward.txt 2>/dev/null || echo 0)"
echo "==> reward: $REWARD"

case "$MODE" in
  oracle) [ "$REWARD" = "1" ] || { echo "FAIL: oracle did not score 1" >&2; exit 1; } ;;
  nop)    [ "$REWARD" = "0" ] || { echo "FAIL: nop did not score 0" >&2; exit 1; } ;;
esac
echo "==> OK"
