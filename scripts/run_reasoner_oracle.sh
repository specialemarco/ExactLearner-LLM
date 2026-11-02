#!/bin/bash

#------------------------- Reasoner as Oracle ----------------------------------------

# Runs the A-induced learner with ELK on the target ontology as the oracle
# (EXACTLEARNER_MODEL=reasoner), over every base set, epsilon, sampler, precomputation
# setting and budget mode. No GPU and no model server: it runs locally, in minutes.
# The recall it reaches is the ceiling for the LLM runs (notebook section 6).
#
#   scripts/run_reasoner_oracle.sh            # every base set, three in parallel
#   scripts/run_reasoner_oracle.sh c2         # one base set
#
# Needs a Java 17 build (mvn -o clean compile) and data_paclo/. Logs go where
# results_tables.py reads them, logs/reasoner/<arm>/<config>/exactlnr-local1.log, and
# a run whose log already says it finished is skipped. Each hypothesis is stored
# without the ABox in results/reasoner-oracle/<config>/<run tag>.owl.

set -euo pipefail

[[ -f pom.xml ]] || { echo "ERROR: run from the repository root" >&2; exit 1; }

JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
JAVA_HEAP="${JAVA_HEAP:-12g}"
SEED="${SEED:-0}"
CFG=src/main/java/org/configurations/experiments/owl2bench
CP="target/classes:$(cat cp.txt)"

"$JAVA" -version 2>&1 | grep -qE 'version "(1[7-9]|[2-9][0-9])' ||
  { echo "ERROR: $JAVA is not Java 17+; set JAVA_HOME" >&2; exit 1; }

run_one() {   # <config> <sampler> <precomp true|false> <budget global|per-round|paclo>
  local config=$1 sampler=$2 precomp=$3 budget=$4
  local arm="${sampler}_$([[ $precomp == true ]] && echo precomp || echo noprecomp)"
  case "$budget" in per-round) arm+="_perround" ;; paclo) arm+="_paclo" ;; esac
  local eps tag
  eps=$(awk '$1 == "epsilon:" { print $2 }' "$CFG/$config.yml")
  tag="$arm-seed$SEED"
  [[ -z "$eps" || "$eps" == 0.2 ]] || tag+="-eps$eps"
  local dir="logs/reasoner/$arm/$config"
  local log="$dir/exactlnr-local1.log"
  local hypo="results/ontologies/expertOntology_${config%%-*}_reasoner_nlp_advanced_$tag.owl"
  local stored="results/reasoner-oracle/$config/$tag.owl"
  if grep -qs "Ontology learned successfully" "$log"; then
    [[ -f "$stored" || ! -f "$hypo" ]] || "$JAVA" -cp "$CP" org.utility.TBoxOnly "$hypo" "$stored" 2>&1 > /dev/null | { grep -v "^SLF4J" || true; } >&2
    echo "skip  $tag ($config)"
    return
  fi
  mkdir -p "$dir"
  local start=$SECONDS
  # The cache is never opened for the reasoner; the path only keeps the shared one out of reach.
  EXACTLEARNER_MODEL=reasoner EXACTLEARNER_SAMPLER="$sampler" EXACTLEARNER_SEED="$SEED" \
  EXACTLEARNER_PRECOMP="$precomp" EXACTLEARNER_PRECOMP_REUSE=false \
  EXACTLEARNER_BUDGET_MODE="$budget" EXACTLEARNER_SAMPLER_REFRESH=off EXACTLEARNER_MAX_SAMPLES=0 \
  EXACTLEARNER_RESUME=false EXACTLEARNER_ELK_UNLOCK=true EXACTLEARNER_ELK_UNLOCK_INTERVAL=2000 \
  EXACTLEARNER_CACHE="${TMPDIR:-/tmp}/reasoner-oracle-cache.sqlite3" EXACTLEARNER_RUN_TAG="$tag" \
    "$JAVA" -Xmx"$JAVA_HEAP" -Dfile.encoding=UTF-8 -Dsun.stdout.encoding=UTF-8 -cp "$CP" \
    org.experiments.LaunchLLMLearnerAInduced "$CFG/$config.yml" true > "$log" 2>&1 || true
  if grep -qs "Ontology learned successfully" "$log" && [[ -f "$hypo" ]]; then
    "$JAVA" -cp "$CP" org.utility.TBoxOnly "$hypo" "$stored" 2>&1 > /dev/null | { grep -v "^SLF4J" || true; } >&2
    echo "done  $tag ($config) in $(( SECONDS - start )) s: $(grep -E '^Micro recall' "$log" | tail -1)"
  else
    echo "FAIL  $tag ($config), see $log"
  fi
}

run_baseset() {
  local base=$1
  for config in "$base-nlp-advanced" "$base-nlp-advanced-eps0.01"; do
    for budget in global per-round paclo; do
      for precomp in false true; do
        for sampler in unweighted weighted; do
          run_one "$config" "$sampler" "$precomp" "$budget"
        done
      done
    done
  done
}

basesets=("$@")
[[ ${#basesets[@]} -gt 0 ]] || basesets=(c1 c2 c3)
for base in "${basesets[@]}"; do
  run_baseset "$base" &
done
wait
