#!/bin/bash

#------------------------- Reasoner as Oracle, budget table ---------------------------

# The reasoner-oracle counterpart of the C2 budget table (notebook section 4): C2,
# unweighted, no precomputation, delta 0.1, the Global budget and paclo's q_i with
# refresh at CE / refresh on fail, at every epsilon of that table. q_i-fail at 0.005 is
# run too, though no LLM run finished there within 12 h: it shows the ceiling.
#
#   scripts/run_reasoner_budget.sh             # seed 11
#   SEEDS="11 12 13" scripts/run_reasoner_budget.sh
#   CONFIGS=c2-nlp-advanced-eps0.001 ARMS=paclo:counterexample scripts/run_reasoner_budget.sh
#
# Needs a Java 17 build (mvn -o clean compile) and data/paclo/. Runs locally, three at
# a time, 2 s to 6 min each. Logs go where results_tables.py reads them:
# logs/reasoner/<arm>/<config>/exactlnr-seed<N>.log; a finished run is skipped.

set -euo pipefail

[[ -f pom.xml ]] || { echo "ERROR: run from the repository root" >&2; exit 1; }

JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
# Not piped into grep -q: under pipefail its early exit fails the pipeline.
[[ $("$JAVA" -version 2>&1) =~ version\ \"(1[7-9]|[2-9][0-9]) ]] ||
  { echo "ERROR: $JAVA is not Java 17+; set JAVA_HOME" >&2; exit 1; }
export JAVA CFG=src/main/java/org/configurations/experiments/owl2bench CP="target/classes:$(cat cp.txt)"

run_one() {   # <seed> <config> <budget global|paclo> <refresh off|counterexample|failed-round>
  local seed=$1 config=$2 budget=$3 refresh=$4 arm=unweighted_noprecomp
  case "$refresh" in counterexample) arm+="_paclo-refreshce" ;; failed-round) arm+="_paclo-refreshfail" ;; esac
  local dir="logs/reasoner/$arm/$config" tag="budget-$arm-seed$seed-$config"
  local log="$dir/exactlnr-seed$seed.log"
  if grep -qs "Ontology learned successfully" "$log"; then echo "skip  $arm $config seed $seed"; return; fi
  mkdir -p "$dir"
  # The cache is never opened for the reasoner; the path only keeps the shared one out of reach.
  EXACTLEARNER_MODEL=reasoner EXACTLEARNER_SAMPLER=unweighted EXACTLEARNER_SEED="$seed" \
  EXACTLEARNER_PRECOMP=false EXACTLEARNER_PRECOMP_REUSE=false \
  EXACTLEARNER_BUDGET_MODE="$budget" EXACTLEARNER_SAMPLER_REFRESH="$refresh" EXACTLEARNER_MAX_SAMPLES=0 \
  EXACTLEARNER_RESUME=false EXACTLEARNER_ELK_UNLOCK=true EXACTLEARNER_ELK_UNLOCK_INTERVAL=2000 \
  EXACTLEARNER_CACHE="${TMPDIR:-/tmp}/reasoner-budget-$tag.sqlite3" EXACTLEARNER_RUN_TAG="$tag" \
    "$JAVA" -Xmx"${JAVA_HEAP:-6g}" -Dfile.encoding=UTF-8 -cp "$CP" \
    org.experiments.LaunchLLMLearnerAInduced "$CFG/$config.yml" true > "$log" 2>&1 || true
  rm -f "${TMPDIR:-/tmp}/reasoner-budget-$tag.sqlite3"
  if grep -qs "Ontology learned successfully" "$log"; then
    echo "done  $arm $config seed $seed: $(grep -E '^Micro recall' "$log" | tail -1)"
  else
    echo "FAIL  $arm $config seed $seed, see $log"
  fi
}
export -f run_one

CONFIGS="${CONFIGS:-c2-nlp-advanced c2-nlp-advanced-eps0.1 c2-nlp-advanced-eps0.05-delta0.1
  c2-nlp-advanced-eps0.01-delta0.1 c2-nlp-advanced-eps0.005}"
# <budget>:<refresh> pairs; e.g. ARMS="paclo:counterexample" for q_i-CE alone.
ARMS="${ARMS:-global:off paclo:counterexample paclo:failed-round}"

for seed in ${SEEDS:-11}; do
  for config in $CONFIGS; do
    for arm in $ARMS; do echo "$seed $config ${arm%%:*} ${arm#*:}"; done
  done
done | xargs -P 3 -L 1 bash -c 'run_one "$@"' _
