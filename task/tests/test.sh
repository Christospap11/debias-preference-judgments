#!/bin/bash
# Verifier entrypoint. pytest and its plugins are baked into environment/Dockerfile,
# so nothing is installed or downloaded here.
#
# Grading runs from a fresh directory that the agent never had access to, with
# PYTHONSAFEPATH=1, so the agent-writable WORKDIR (/app) never lands on the grading
# interpreter's import path and no /app/conftest.py is auto-collected.
mkdir -p /logs/verifier

gradedir="$(mktemp -d)"
cd "$gradedir" || exit 0

PYTHONSAFEPATH=1 python3 -m pytest \
    -p no:cacheprovider \
    --rootdir="$gradedir" \
    --ctrf /logs/verifier/ctrf.json \
    /tests/test_outputs.py -rA
status=$?

if [ "$status" -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi

exit 0
