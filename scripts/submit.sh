#!/bin/bash

#------------------------- Submit Script ---------------------------------------------

# Submits ExactLearner-LLM experiments to Slurm: one model with one config, as one
# job or as a batch of repeats with different seeds. Each job runs
# scripts/run_experiment.sh. Run from the repository root, on a login node.
#
#   scripts/submit.sh <model> <config> [name=value ...]
#   scripts/submit.sh mistral-7b owl2bench/c2-nlp-advanced sampler=weighted repeats=10
#
# <model> is scripts/models/<model>.env. <config> is a path, or a name under
# src/main/java/org/configurations/experiments without the .yml. Parameters,
# first value the default:
#
#   precomp=false|true|reuse|only
#                               reuse: repeats replay the first one's precomputation;
#                               only: stop after it, evaluated (eval=baris), no learning loop
#   eval=baris|none             evaluation after the loop; default off for sampler=pac
#   cache=shared|fresh|<path>   fresh: a new cache file for this job
#   sampler=unweighted|weighted|pac
#   budget=global|per-round|paclo   paclo: upstream's growing q_i per equivalence query
#   refresh=off|counterexample|failed-round|both|precomp
#                               recompute the A-induced sampler's weights against the
#                               hypothesis: after each counterexample, and/or after a
#                               round without one (then retry it once; per-round budgets only);
#                               precomp: once, after precomputation (precomp=true|reuse)
#   maxsamples=0|N              stop after N candidates in total, whatever the budget
#   resume=false|true           continue from the previous job's checkpoint
#   seed=N                      sampler seed, for whichever sampler runs
#   repeats=N                   N jobs with seeds seed..seed+N-1
#   after=<jobid>               start once that job ends, however it ends (e.g. to
#                               answer from the query cache it filled)
#   temperature=0|<T>           sampling temperature; non-zero runs as <model>-t<T>
#   sysprompt=system|user       user: the system prompt goes in the user turn (DeepSeek's
#                               advice for R1); runs as <model>-sysuser
#
# They reach the job as EXACTLEARNER_* variables, which sbatch passes on.

#------------------------- Safety Settings -------------------------------------------

set -euo pipefail # Exit on any error or unset variable, and on a failure in a pipe

die() { echo "ERROR: $*" >&2; exit 1; }

#------------------------- Model and Config ------------------------------------------

MODEL="$1"
CONFIG="src/main/java/org/configurations/experiments/$2.yml"
shift 2

#------------------------- Parameters ------------------------------------------------

# Defaults, then each name=value argument overrides one of them
REPEATS=1
AFTER=""
export EXACTLEARNER_SAMPLER=unweighted EXACTLEARNER_PRECOMP=false
for arg in "$@"; do
  value="${arg#*=}"
  case "$arg" in
    precomp=true|precomp=false)     export EXACTLEARNER_PRECOMP="$value" ;;
    precomp=reuse)                  export EXACTLEARNER_PRECOMP=true EXACTLEARNER_PRECOMP_REUSE=true ;;
    precomp=only)                   export EXACTLEARNER_PRECOMP=true EXACTLEARNER_PRECOMP_ONLY=true ;;
    eval=baris)                     export EXACTLEARNER_EVAL=true ;;
    eval=none)                      export EXACTLEARNER_EVAL=false ;;
    cache=shared)                   ;;
    cache=?*)                       export EXACTLEARNER_CACHE="$value" ;;   # the job names a fresh one
    budget=global|budget=per-round|budget=paclo) export EXACTLEARNER_BUDGET_MODE="$value" ;;
    refresh=off|refresh=counterexample|refresh=failed-round|refresh=both|refresh=precomp)
                                    export EXACTLEARNER_SAMPLER_REFRESH="$value" ;;
    maxsamples=*)                   [[ "$value" =~ ^[0-9]+$ ]] || die "maxsamples=$value is not a whole number"
                                    export EXACTLEARNER_MAX_SAMPLES="$value" ;;
    resume=true|resume=false)       export EXACTLEARNER_RESUME="$value" ;;
    sampler=weighted|sampler=unweighted|sampler=pac) export EXACTLEARNER_SAMPLER="$value" ;;
    seed=*)                         export EXACTLEARNER_SEED="$value" ;;
    repeats=*)                      REPEATS="$value" ;;
    after=*)                        [[ "$value" =~ ^[0-9]+$ ]] || die "after=$value is not a job id"
                                    AFTER="afterany:$value" ;;
    temperature=*)                  export EXACTLEARNER_TEMPERATURE="$value" ;;
    sysprompt=system)               ;;
    sysprompt=user)                 export EXACTLEARNER_SYSTEM_IN_USER=true ;;
    *) die "bad parameter: $arg" ;;
  esac
done

# Checked here so a bad combination fails now, not after the model has loaded.
PRECOMP_ONLY="${EXACTLEARNER_PRECOMP_ONLY:-false}"
if [[ "$PRECOMP_ONLY" == true ]]; then
  # Its figures are the evaluation's; without one the run measures nothing.
  [[ "${EXACTLEARNER_EVAL:-true}" == true ]] || die "precomp=only needs the evaluation; drop eval=none"
  export EXACTLEARNER_EVAL=true
fi
BUDGET="${EXACTLEARNER_BUDGET_MODE:-global}"
REFRESH="${EXACTLEARNER_SAMPLER_REFRESH:-off}"
MAX_SAMPLES="${EXACTLEARNER_MAX_SAMPLES:-0}"
if [[ "$REFRESH" != off && "$EXACTLEARNER_SAMPLER" == pac ]]; then
  die "refresh=$REFRESH needs an A-induced sampler (sampler=weighted|unweighted)"
fi
if [[ "$REFRESH" == precomp && ("$EXACTLEARNER_PRECOMP" != true || "$PRECOMP_ONLY" == true) ]]; then
  die "refresh=precomp refreshes after precomputation, before the loop: needs precomp=true or precomp=reuse"
fi
if [[ ("$REFRESH" == failed-round || "$REFRESH" == both) && "$BUDGET" == global ]]; then
  die "refresh=$REFRESH retries a failed round, which needs budget=per-round or budget=paclo"
fi

#------------------------- Load the Experiment and Model Settings --------------------

# Exported because the job sources both again: the variables they set are not.
export EXACTLEARNER_ENV="scripts/experiment.env"
export EXACTLEARNER_MODEL_ENV="scripts/models/$MODEL.env"

# The model file comes second, so it wins. Its WALLTIME defaults to 24 h unless set;
# a precomputation alone takes minutes (a reasoning model longer), so 4 h for it.
[[ "$PRECOMP_ONLY" == true ]] && export WALLTIME="${WALLTIME:-04:00:00}"
set +u
source "$EXACTLEARNER_ENV"
source "$EXACTLEARNER_MODEL_ENV"
set -u
#[[ -n "${MODEL_ROOT:-}" ]] || die "MODEL_ROOT is not set in $EXACTLEARNER_ENV"

# A non-zero temperature samples, so its answers must not share the query cache
# with greedy ones, whose key is (model, system prompt, question): it runs under
# its own model name, which also names its logs and results. temperature= on the
# command line beats TEMPERATURE in the model file.
TEMPERATURE="${EXACTLEARNER_TEMPERATURE:-${TEMPERATURE:-0}}"
[[ "$TEMPERATURE" =~ ^[0-9]*\.?[0-9]+$ ]] || die "temperature=$TEMPERATURE is not a number"
if awk -v t="$TEMPERATURE" 'BEGIN { exit !(t + 0 != 0) }'; then
  MODEL_NAME="$MODEL_NAME-t$TEMPERATURE"
fi
# Same reason: the cache key holds the system prompt, not where it was put.
[[ "${EXACTLEARNER_SYSTEM_IN_USER:-false}" == true ]] && MODEL_NAME="$MODEL_NAME-sysuser"

#------------------------- Experiment Arm --------------------------------------------

# Logs go to logs/<model>/<arm>/<config>/, and the run tag <arm>-seed<N>[-eps<E>]
# names the per-run files in results/ontologies/.
ARM="${EXACTLEARNER_SAMPLER}_precomp"
if [[ "$EXACTLEARNER_PRECOMP" == false ]]; then
  ARM="${EXACTLEARNER_SAMPLER}_noprecomp"
fi
# A non-default budget, refresh or cap is a third part, e.g.
# unweighted_noprecomp_paclo-refreshfail-cap5000, so those runs neither share a
# folder with the paper's arms nor overwrite their results files.
VARIANT=""
case "$BUDGET" in per-round) VARIANT+="-perround" ;; paclo) VARIANT+="-paclo" ;; esac
case "$REFRESH" in
  counterexample) VARIANT+="-refreshce" ;;
  failed-round)   VARIANT+="-refreshfail" ;;
  both)           VARIANT+="-refreshboth" ;;
  precomp)        VARIANT+="-refreshprecomp" ;;
esac
[[ "$MAX_SAMPLES" -gt 0 ]] && VARIANT+="-cap$MAX_SAMPLES"
# No loop, so no budget, refresh or cap: e.g. unweighted_precomp_only.
[[ "$PRECOMP_ONLY" == true ]] && VARIANT="-only"
[[ -n "$VARIANT" ]] && ARM="${ARM}_${VARIANT#-}"

#------------------------- Epsilon Tag -----------------------------------------------

# Epsilon is set in the config, and a *-eps<E> config name gives it its own log
# folder, but not its own results/ files: those are named without
# the config, so a non-default epsilon (the launcher's is 0.2) tags the run.
EPSILON=$(awk '$1 == "epsilon:" { print $2 }' "$CONFIG")
EPS_TAG=""
if [[ -n "$EPSILON" ]] && awk -v e="$EPSILON" 'BEGIN { exit !(e + 0 != 0.2) }'; then
  EPS_TAG="-eps$EPSILON"
fi

#------------------------- Log Folder ------------------------------------------------

export EXACTLEARNER_ARM="$ARM"
export EXACTLEARNER_LOG_DIR="logs/$MODEL_NAME/$ARM/$(basename "$CONFIG" .yml)"
mkdir -p "$EXACTLEARNER_LOG_DIR"   # sbatch does not create it, and the job fails at launch

#------------------------- Submission Summary ----------------------------------------

echo "$MODEL_NAME ($MODEL) | $CONFIG | ${GPUS} tp=${TENSOR_PARALLEL} batch=${EXACTLEARNER_BATCH_SIZE} time=$WALLTIME mem=$MEMORY"
echo "logs -> $EXACTLEARNER_LOG_DIR/"

#------------------------- sbatch Call -----------------------------------------------

# The Slurm options that vary per model or machine. The other Slurm options are the
# #SBATCH lines in run_experiment.sh.
# GPU_TYPE (scripts/experiment.env) pins the GPU model: on Fox, accel's H100s have
# no kernel image for its vLLM; Olivia sets it empty.
GPU_TYPE="${GPU_TYPE-a100}"
DEPENDENCY="$AFTER"
submit() {
  sbatch --parsable --account="$SBATCH_ACCOUNT" --gpus-per-node="${GPU_TYPE:+$GPU_TYPE:}$GPUS" \
    --time="$WALLTIME" --mem="$MEMORY" \
    ${DEPENDENCY:+--dependency="$DEPENDENCY"} \
    --output="$EXACTLEARNER_LOG_DIR/%x-%j.log" \
    scripts/run_experiment.sh "$CONFIG"
}

#------------------------- Notification ----------------------------------------------

curl -s -o /dev/null -d "Experiment submitted: $MODEL_NAME" https://ntfy.sh/exact-llm || true

#------------------------- Single Run ------------------------------------------------

# Seed 0 unless seed= was given
if [[ "$REPEATS" -eq 1 ]]; then
  export EXACTLEARNER_RUN_TAG="$ARM-seed${EXACTLEARNER_SEED:-0}$EPS_TAG"
  echo "Submitted batch job $(submit) (tag=$EXACTLEARNER_RUN_TAG)"
  exit 0
fi

#------------------------- Repeats ---------------------------------------------------

# One job per seed, starting from 1 unless seed= was given
first_seed="${EXACTLEARNER_SEED:-1}"

for (( seed = first_seed; seed < first_seed + REPEATS; seed++ )); do
  export EXACTLEARNER_SEED=$seed
  export EXACTLEARNER_RUN_TAG="$ARM-seed$seed$EPS_TAG"

  job=$(submit)
  echo "Submitted batch job $job (seed=$seed tag=$EXACTLEARNER_RUN_TAG${DEPENDENCY:+, after ${DEPENDENCY#afterany:}})"

  # precomp=reuse: the other repeats wait for the first, which records the
  # precomputation. afterany, not afterok: a walltime kill exits non-zero long
  # after the record is written. Cancelling the first starts the rest, so scancel all.
  if [[ "${EXACTLEARNER_PRECOMP_REUSE:-false}" == true && "$DEPENDENCY" == "$AFTER" ]]; then
    DEPENDENCY="afterany:$job"
  fi
done


