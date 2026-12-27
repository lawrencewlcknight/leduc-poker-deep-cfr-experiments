# Experiment 37. Another 24 solver hours for the selected Leduc Deep CFR configuration

Does the improvement in exploitability continue beyond 36 hours? Resume all five
learners from `exp33-compact36h-160c51c-r1`. Each task starts from its own
full checkpoint and continues until the first 50-iteration block that brings
that learner to at least 24 additional solver hours. Experiment 33 is read only.

| Seed | Saved iteration | Saved hours | Target hours |
| ---: | ---: | ---: | ---: |
| 1234 | 9,650 | 36.144 | 60.144 |
| 2025 | 9,450 | 36.124 | 60.124 |
| 31415 | 9,450 | 36.185 | 60.185 |
| 27182 | 8,950 | 36.137 | 60.137 |
| 16180 | 9,700 | 36.134 | 60.134 |

These times are rounded for display. The job uses each original clock at full
precision. Solver time includes traversals, advantage fitting, scheduled
average-policy fitting and diagnostics. Checkpointing, additional snapshot
recording and uploads are outside this clock. Allow about 25 elapsed hours
plus provisioning and initial transfers, based on Experiment 33. The wall
limit per task is 36 hours.

## Training and storage

The five tasks run concurrently in `praxis-citron-391817` / `us-central1`.
Each has a separate `n2-standard-4` VM with four vCPUs, 16 GB RAM, four
training threads and a 200 GB disk. The regional results bucket
`gs://praxis-citron-391817-leduc-poker-results` is in `europe-west1`.

The Batch file embeds the continuation code, parent manifest, environment
lock and per-seed targets. Each VM downloads the original Experiment 33
source archive and its own checkpoint using the exact Cloud Storage object
generations in [parent_manifest.json](parent_manifest.json). The VM checks
the archive, recorded files, checkpoint size and checksum, Python 3.11.2
environment and saved learner before training. The archived trainer also
checks the source tree and configuration when it resumes. The wrapper stays
outside that tree. No new source archive upload or Git checkout is required.

This preserves the policy and advantage networks, optimisers, three compact
five-million-record reservoirs, random streams and training counters. Policy
fitting remains scheduled every 10 iterations and exact evaluation every 25.
The original trainer saves the full state every six solver hours and at the
endpoint. Memory monitoring remains enabled. The Batch configuration retains
the Experiment 33 Debian 12 image. That image is deprecated, so check its
availability before reusing this configuration for later studies.

## Prepare and submit

Run this block from the experiment repository root. The final command starts
a paid Batch job. Save the printed run ID to locate the results.

```bash
bash <<'BASH'
set -euo pipefail
PROJECT=praxis-citron-391817
BUCKET=gs://praxis-citron-391817-leduc-poker-results
LOCATION=$(gcloud storage buckets describe "$BUCKET" --project "$PROJECT" --format='value(location,location_type)')
if [[ "$LOCATION" != $'EUROPE-WEST1\tregion' ]]; then
  echo "Unexpected bucket location $LOCATION" >&2
  exit 1
fi
RUN_ID="exp37-selected60h-$(date -u +%Y%m%d-%H%M%S)"
echo "$RUN_ID"
python3 -m experiments.leduc_poker.deep_cfr_selected_60h_continuation.run \
  --run-id "$RUN_ID" --output "outputs/$RUN_ID/job.json"
gcloud batch jobs submit "$RUN_ID-train" --project "$PROJECT" --location us-central1 \
  --config "outputs/$RUN_ID/job.json"
BASH
```

The generator can run offline. It only writes a job file. Each worker claims
a new `$RUN_ID/train/seed_<seed>` prefix before writing results. In that
prefix, `parent_reference/` contains the original metadata and measurements.
The full curve retains the previous observations. The archived trainer still
identifies itself as Experiment 33 in its own metadata. Use `continuation.json`,
`cloud_run_claim.json` and `analysis/continuation_summary.json` for the
Experiment 37 identity, parent and budget.

## Recover interrupted seeds

Wait until the affected tasks have stopped. Use the original Experiment 37
run ID, a new Batch job name and only the unfinished seeds. The example below
assumes seeds 2025 and 16180 stopped after the initial checkpoint upload.
Recovery loads their latest full saved states. It keeps the original cumulative
targets and can repeat work since the last full checkpoint.

```bash
RUN_ID=exp37-selected60h-YYYYMMDD-HHMMSS
python3 -m experiments.leduc_poker.deep_cfr_selected_60h_continuation.run \
  --run-id "$RUN_ID" --resume --seeds 2025,16180 \
  --output "outputs/$RUN_ID/recovery.json"
gcloud batch jobs submit "$RUN_ID-r1" --project praxis-citron-391817 \
  --location us-central1 --config "outputs/$RUN_ID/recovery.json"
```

## Compare the five seeds

The principal comparison uses exact exploitability (NashConv/2 in antes per
game) at the Experiment 33 endpoint and at the end of each seed's additional
24 hours. The report also selects the first evaluation of a newly fitted
policy at or after 36, 42, 48, 54 and 60 hours. The 60-hour policy can precede
the final policy. The 48-to-60 and 54-to-60 changes measure late progress.
A negative change indicates lower exploitability. The analysis reports
means and standard errors across seeds, pairing changes within seed.

After all tasks finish, replace the example run ID below. Only the small
summary, curve and resource log are downloaded for each seed.

```bash
bash <<'BASH'
set -euo pipefail
RUN_ID=exp37-selected60h-YYYYMMDD-HHMMSS
ROOT="gs://praxis-citron-391817-leduc-poker-results/$RUN_ID/train"
RESULTS="outputs/$RUN_ID-results"
for seed in 1234 2025 31415 27182 16180; do
  from="$ROOT/seed_$seed"
  dest="$RESULTS/seed_$seed"
  mkdir -p "$dest/analysis"
  gcloud storage cp "$from/analysis/continuation_summary.json" "$dest/analysis/"
  gcloud storage cp "$from/checkpoint_curves.csv" "$from/resource_usage.txt" "$dest/"
done
python3 -m experiments.leduc_poker.deep_cfr_selected_60h_continuation.analyse \
  --source "$RESULTS" --output "$RESULTS/aggregate_summary.json"
BASH
```
