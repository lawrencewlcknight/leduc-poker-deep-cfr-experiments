#!/usr/bin/env bash
# Default generates a reviewable job specification. Only run/resume/smoke-cloud submit.
set -Eeuo pipefail
ACTION="${1:-dry-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILDER="$SCRIPT_DIR/single_deep_cfr_steinberger_reference_batch.py"
MODULE="experiments.leduc_poker.single_deep_cfr_steinberger_reference.run"
if [[ "$ACTION" == "smoke-local" ]]; then
  cd "$REPO_DIR"
  exec python3 -m "$MODULE" train --smoke --seed 1234 --training-hours 0.00001 --max-iterations 2 \
    --output-dir "${SMOKE_OUTPUT:-/tmp/deep-cfr-exp32-smoke}"
fi
case "$ACTION" in dry-run|run|resume|smoke-cloud|status) ;; *)
  echo "Usage: $0 [dry-run|run|resume|smoke-local|smoke-cloud|status]" >&2; exit 2 ;;
esac
PROJECT_ID="${PROJECT_ID:-praxis-citron-391817}"
REGION="${REGION:-us-central1}"
: "${RUN_ID:?Set RUN_ID to a unique Batch-compatible experiment name}"
if [[ ! "$RUN_ID" =~ ^[a-z][a-z0-9-]{0,45}[a-z0-9]$ ]]; then
  echo "RUN_ID must be 2-47 lowercase letters, digits or hyphens" >&2; exit 2
fi
if [[ "$ACTION" == "status" ]]; then
  exec gcloud batch jobs list --project "$PROJECT_ID" --location "$REGION" \
    --filter="name:${RUN_ID}" --format='table(name.basename(),status.state,createTime)'
fi
BUCKET="${BUCKET:-gs://${PROJECT_ID}-leduc-poker-results}"
if [[ "$PROJECT_ID" == "praxis-citron-391817" ]]; then
  SA_EMAIL="${SA_EMAIL:-leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com}"
fi
: "${SA_EMAIL:?Set SA_EMAIL for the selected project}"
: "${REPO_REF:?Set REPO_REF to the full pushed commit SHA}"
if [[ "$BUCKET" == gs://* ]]; then BUCKET_ROOT="${BUCKET%/}"; else BUCKET_ROOT="gs://${BUCKET%/}"; fi
JOB_JSON="${JOB_JSON:-/tmp/${RUN_ID}-exp32.json}"
KIND=train
if [[ "$ACTION" == "smoke-cloud" ]]; then KIND=smoke; fi
# Keep this array nonempty: macOS Bash 3.2 treats an empty array as unset under -u.
FLAGS=(--kind "$KIND")
if [[ "$ACTION" == "resume" ]]; then FLAGS+=(--resume); fi
if [[ -n "${MAX_ITERATIONS:-}" && -n "${ITERATIONS:-}" && "${MAX_ITERATIONS:-}" != "${ITERATIONS:-}" ]]; then
  echo "MAX_ITERATIONS and its legacy ITERATIONS alias must agree when both are set" >&2; exit 2
fi
PILOT_ITERATIONS="${MAX_ITERATIONS:-${ITERATIONS:-}}"
if [[ -n "$PILOT_ITERATIONS" ]]; then FLAGS+=(--max-iterations "$PILOT_ITERATIONS"); fi
python3 "$BUILDER" --output "$JOB_JSON" --repo-ref "$REPO_REF" \
  --region "$REGION" \
  --run-id "$RUN_ID" --bucket-root "$BUCKET_ROOT" --service-account "$SA_EMAIL" \
  --seeds "${SEEDS:-1234,2025,31415,27182,16180}" --parallelism "${PARALLELISM:-5}" \
  --training-hours "${TRAINING_HOURS:-36}" --max-wall-hours "${MAX_WALL_HOURS:-96}" "${FLAGS[@]}"
if [[ "$ACTION" == "dry-run" ]]; then
  echo "Prepared Experiment 32 for project $PROJECT_ID, region $REGION."
  echo "Artifacts: $BUCKET_ROOT/$RUN_ID/"
  exit 0
fi
if [[ "$ACTION" == "resume" && -z "${JOB_ID:-}" ]]; then
  JOB_ID="${RUN_ID}-resume-$(date -u '+%H%M%S')"
fi
JOB_ID="${JOB_ID:-${RUN_ID}-${KIND}}"
gcloud batch jobs submit "$JOB_ID" --project "$PROJECT_ID" --location "$REGION" --config "$JOB_JSON"
echo "Submitted $JOB_ID. Artifacts: $BUCKET_ROOT/$RUN_ID/"
