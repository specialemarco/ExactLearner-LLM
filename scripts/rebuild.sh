#!/bin/bash
# Rebuild target/classes (and refresh cp.txt if pom.xml changed or cp.txt is missing).
# Run from the repo root on a login node.
#
#   scripts/rebuild.sh              # clean compile + auto-refresh cp.txt when needed
#   scripts/rebuild.sh --classpath  # force cp.txt regeneration
#
# `clean` is not optional: without it Maven can print "Nothing to compile" and
# exit 0 after real edits, leaving jobs running old classes.

set -euo pipefail

FORCE_CP=false
[[ "${1:-}" == "--classpath" ]] && FORCE_CP=true

set +u
source scripts/experiment.env
set -u
source scripts/modules.sh
load_modules build || exit 1

find src -type d -name .ipynb_checkpoints -exec rm -rf {} + 2>/dev/null || true

out=$(mvn -o -DskipTests clean compile 2>&1) || { echo "$out"; echo "BUILD FAILED"; exit 1; }
echo "BUILD SUCCESS"

if $FORCE_CP || [[ ! -f cp.txt || pom.xml -nt cp.txt ]]; then
  echo "Updating cp.txt from pom.xml..."
  cp_out=$(mvn -o dependency:build-classpath -Dmdep.outputFile=cp.txt 2>&1) || {
    echo "$cp_out"
    echo "CLASSPATH BUILD FAILED (if ~/.m2 is cold, run without -o once on a login node)"
    exit 1
  }
  echo "CLASSPATH OK"
fi
