# Experiment 36. A further 24 active hours for the five Leduc Deep CFR learners

Resume the five paper-derived learners from
`exp35-paper-fhp72h-20261215-002036`. The question is whether the apparent
plateau at 72 active hours persists through another day of training. Each
seed has its own concurrent `n2-standard-4` VM with 4 vCPUs, 16 GB RAM,
four CPU training threads and a 200 GB disk. Batch runs in
`praxis-citron-391817` / `us-central1`. The regional results bucket
`gs://praxis-citron-391817-leduc-poker-results` is in `europe-west1`.

## Training and comparison

Every task adds 86,400 seconds to the actual active time in its Experiment 35
checkpoint. The unchanged trainer accepts a cumulative target and finishes
the first full outer iteration that reaches it. The following values are
rounded for display. The job uses the original timestamps at full precision.

| Seed | Saved iteration | Active hours saved | Cumulative target (hours) |
| ---: | ---: | ---: | ---: |
| 1234 | 139 | 72.100 | 96.100 |
| 2025 | 138 | 72.427 | 96.427 |
| 31415 | 134 | 72.392 | 96.392 |
| 27182 | 127 | 72.114 | 96.114 |
| 16180 | 137 | 72.373 | 96.373 |

Active time covers traversal and advantage fitting. Average-policy fitting,
exact evaluation, saving and transfers use separate clocks. Experiment 35
took about 54.3 elapsed hours for 36.1 active hours per seed. Allow about
36–37 elapsed hours for this stage, plus provisioning and transfers. Each
task has a 72-hour wall limit.

The job checks out the original learner at
`e14d4e20bade24981d9569a0f685f568b1df878f`. It checks the source hashes
and pinned Python 3.11.2 environment, including PyTorch 2.15.0+cpu and
OpenSpiel 2.0.2. It retains the Experiment 35 Batch image, network, solver,
reservoirs, optimiser state, random streams, counters and evaluation schedule.
Full checkpoints remain scheduled every two active hours. The original
recorder fits and evaluates policies at half-hour boundaries, with a final
evaluation at the end of the budget.

The primary result is exact exploitability (NashConv/2 in antes per game)
at the final scheduled policy and its paired change from Experiment 35.
The report also records the first policies crossing 36, 72, 78, 84, 90 and
96 cumulative hours. The 96-hour policy can precede the final one. Comparing
72 to 96 and the final six and twelve hours uses common time boundaries.
Summaries use the mean and standard error across the five seeds, with
paired differences computed within each seed. These are repeated measurements
of the same learners.

## Prepare and submit

Run the following block from the repository root to start all five workers.
Only the final command submits a paid Batch job. The generator can also run
offline on its own. It embeds the worker, dependency lock, source manifest
and targets in the JSON, so each VM needs only the original learner commit.

```bash
bash <<'BASH'
set -euo pipefail
PROJECT=praxis-citron-391817
BUCKET=gs://praxis-citron-391817-leduc-poker-results
LOCATION=$(gcloud storage buckets describe "$BUCKET" --project "$PROJECT" --format='value(location,location_type)')
[[ "$LOCATION" == $'EUROPE-WEST1\tregion' ]] || { echo "Unexpected bucket location: $LOCATION" >&2; exit 1; }
RUN_ID="exp36-paper-fhp96h-$(date -u +%Y%m%d-%H%M%S)"
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation.run \
  --run-id "$RUN_ID" --output "outputs/$RUN_ID/job.json"
gcloud batch jobs submit "$RUN_ID" --project "$PROJECT" --location us-central1 \
  --config "outputs/$RUN_ID/job.json"
BASH
```

## Checkpoints and recovery

`parent_manifest.json` pins the full Experiment 35 `latest.pt` object
generation, byte size and MD5 for each seed. The worker checks the saved
metadata, checkpoint, 72-hour endpoint and previous resume count before
training. All initial tasks use `--resume` on the original trainer. A separate
create-only claim protects each new output prefix from accidental reuse.
Experiment 35 is read only. The imported learner is retained at
`checkpoints/end_72h.pt`. The Experiment 35 metadata and timing are in
`parent_reference/`, with the earlier Experiment 34 records nested below it.
The original trainer's own records still identify Experiment 31. The new
`cohort.json`, claim, origin and continuation summary identify Experiment 36.

To recover interrupted workers after they have stopped, use the same
Experiment 36 output ID and a new Batch job name. Set `RUN_ID` to the
original Experiment 36 ID and list only the unfinished seeds. For example,

```bash
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation.run \
  --run-id "$RUN_ID" --resume --seeds 2025,16180 --output "outputs/$RUN_ID/recovery.json"
gcloud batch jobs submit "${RUN_ID}-r1" --project praxis-citron-391817 \
  --location us-central1 --config "outputs/$RUN_ID/recovery.json"
```

Recovery uses the latest full learner state from that Experiment 36 prefix
and the original seed-specific target. It requires a matching claim and
checkpoint. Completed states are rejected. If only reporting failed, use
the saved continuation worker's `report` action on the completed output.

## Analyse the completed run

Set `RUN_ID` to the submitted Experiment 36 ID. This retrieves the small
summary, learning curve and timing files for each seed. Full checkpoints
and policy snapshots stay in storage.

```bash
RESULTS="outputs/$RUN_ID-results"
REMOTE="gs://praxis-citron-391817-leduc-poker-results/$RUN_ID"
for SEED in 1234 2025 31415 27182 16180; do
  DIR="$RESULTS/seed_$SEED"
  mkdir -p "$DIR/analysis"
  gcloud storage cp "$REMOTE/seed_$SEED/analysis/continuation_summary.json" "$DIR/analysis/"
  gcloud storage cp "$REMOTE/seed_$SEED/checkpoint_curves.csv" "$REMOTE/seed_$SEED/resource_usage.txt" "$DIR/"
done
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_96h_continuation.analyse \
  --source "$RESULTS" --output "$RESULTS/aggregate_summary.json"
```

The aggregate requires all five matching runs. The worker checks that the
inherited learning curve is intact, that the endpoint agrees with the last
recorded policy and that each seed received its full extension.
