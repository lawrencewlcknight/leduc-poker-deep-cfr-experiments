#!/usr/bin/env bash
# Generate both job files before starting either five-seed continuation.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:---prepare}
if (( $# > 1 )) || [[ "$mode" != --prepare && "$mode" != --submit ]]; then
  echo "Usage: bash gcp/launch_exp36_exp37.sh [--prepare|--submit]" >&2
  exit 2
fi

project=praxis-citron-391817
region=us-central1
bucket=gs://praxis-citron-391817-leduc-poker-results
stamp=$(date -u +%Y%m%d-%H%M%S)
paper_id="exp36-paper-fhp96h-$stamp"
selected_id="exp37-selected60h-$stamp"

python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation.run \
  --run-id "$paper_id" --output "outputs/$paper_id/job.json"
python3 -m experiments.leduc_poker.deep_cfr_selected_60h_continuation.run \
  --run-id "$selected_id" --output "outputs/$selected_id/job.json"

echo "Experiment 36    $paper_id"
echo "Experiment 37    $selected_id-train"
if [[ "$mode" == --prepare ]]; then
  exit 0
fi

location=$(gcloud storage buckets describe "$bucket" --project "$project" \
  --format='value(location,location_type)')
if [[ "$location" != $'EUROPE-WEST1\tregion' ]]; then
  echo "Unexpected results bucket location $location. Neither job was submitted." >&2
  exit 1
fi

submit_job() {
  local job_id="$1" config_path="$2"
  if ! gcloud batch jobs submit "$job_id" --project "$project" --location "$region" \
      --config "$config_path"; then
    echo "Could not confirm submission of $job_id. Check its status before retrying." >&2
    echo "Keep $config_path and retry only the missing job with the same ID." >&2
    return 1
  fi
}

submit_job "$paper_id" "outputs/$paper_id/job.json"
submit_job "$selected_id-train" "outputs/$selected_id/job.json"
