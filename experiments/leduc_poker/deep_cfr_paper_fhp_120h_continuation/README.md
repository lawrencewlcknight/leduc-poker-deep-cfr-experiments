# Experiment 38. Another 24 active hours for the five Experiment 36 learners

Does exact exploitability continue to fall as the paper-derived Leduc Deep CFR
learners move from 96 to 120 active hours? Each task resumes one full learner
from `exp36-paper-fhp96h-20261227-225651` and adds 86,400 seconds to its
saved active time. The original trainer finishes the first complete iteration
that reaches this target. The job uses full precision for the times below.

| Seed | Last saved iteration | Active hours saved | Cumulative target (hours) |
| ---: | ---: | ---: | ---: |
| 1234 | 182 | 96.131 | 120.131 |
| 2025 | 184 | 96.914 | 120.914 |
| 31415 | 178 | 96.454 | 120.454 |
| 27182 | 172 | 96.404 | 120.404 |
| 16180 | 182 | 96.538 | 120.538 |

Active time includes traversal and advantage fitting. Fitting the average
policy took about 12 additional hours per seed in Experiment 36. Allow
roughly 36–37 elapsed hours for training, plus provisioning and transfers.
Each task has a 72-hour wall time limit. The five tasks run in parallel,
each on a separate `n2-standard-4` VM with 4 vCPUs, 16 GB RAM, four training
threads and a 200 GB balanced persistent disk.

## What the comparison measures

The primary comparison is the change in exact exploitability (NashConv/2 in
antes per game) from each saved Experiment 36 policy to its final Experiment 38
policy. A negative change means improvement. Report the mean and standard
error of the five within-seed changes.

For a comparison at common times, the analysis also uses the first recorded
policy reaching each milestone. Seed 2025 first crossed 96 hours at iteration
183 but trained through iteration 184. Its continuation starts from 184.
The analysis keeps these policies distinct and reports changes from 96, 108
and 114 hours to 120 hours. It retains the earlier curve and records the
102-hour milestone as well.

## Prepare and submit

Run from the repository root. The Python command builds the job locally.
Only the final `gcloud batch jobs submit` command starts a paid job.

```bash
bash <<'BASH'
set -euo pipefail
PROJECT=praxis-citron-391817
BUCKET=gs://praxis-citron-391817-leduc-poker-results
LOCATION=$(gcloud storage buckets describe "$BUCKET" --project "$PROJECT" --format='value(location,location_type)')
[[ "$LOCATION" == $'EUROPE-WEST1\tregion' ]] || { echo "Unexpected bucket location $LOCATION" >&2; exit 1; }
RUN_ID="exp38-paper-fhp120h-$(date -u +%Y%m%d-%H%M%S)"
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_120h_continuation.run \
  --run-id "$RUN_ID" --output "outputs/$RUN_ID/job.json"
gcloud batch jobs submit "$RUN_ID" --project "$PROJECT" --location us-central1 \
  --config "outputs/$RUN_ID/job.json"
BASH
```

## Checkpoint integrity and recovery

The job embeds the worker, `parent_manifest.json`, dependency lock and targets.
Each VM checks out the original trainer at
`e14d4e20bade24981d9569a0f685f568b1df878f` and verifies the source and
environment. It uses the same Batch image and Python 3.11.2, PyTorch
2.15.0+cpu and OpenSpiel 2.0.2 versions as Experiment 36.

The worker reads the pinned generation of each seed's `checkpoints/latest.pt`
and verifies its size, checksum, identity, counters, clocks and last policy
score before training. It preserves the networks, reservoirs, optimiser and
random state. The original fitting, evaluation and checkpoint schedules continue.
Each seed writes to a new prefix protected against reuse. The imported state
is kept as `checkpoints/end_96h.pt` and the previous metadata and learning
curve are archived under `parent_reference/`. The original trainer records
Experiment 31 in its own logs. The continuation summary identifies Experiment 38.

If a task stops after saving a full continuation checkpoint, set `RUN_ID` to
the original Experiment 38 ID. Use a new Batch job name and list only the
interrupted seeds. For example, to recover seed 2025 after its worker stops, run

```bash
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_120h_continuation.run \
  --run-id "$RUN_ID" --resume --seeds 2025 --output "outputs/$RUN_ID/recovery.json"
gcloud batch jobs submit "$RUN_ID-r1" --project praxis-citron-391817 \
  --location us-central1 --config "outputs/$RUN_ID/recovery.json"
```

Recovery retains each original target. It requires a matching run, seed,
hardware configuration and checkpoint and rejects completed learners.

## Analyse the five completed seeds

Set `RUN_ID` to the submitted Experiment 38 ID. This downloads the summaries,
learning curves and timing records. Full checkpoints stay in Cloud Storage.

```bash
RESULTS="outputs/$RUN_ID-results"
REMOTE="gs://praxis-citron-391817-leduc-poker-results/$RUN_ID"
for SEED in 1234 2025 31415 27182 16180; do
  DIR="$RESULTS/seed_$SEED"
  mkdir -p "$DIR/analysis"
  gcloud storage cp "$REMOTE/seed_$SEED/analysis/continuation_summary.json" "$DIR/analysis/"
  gcloud storage cp "$REMOTE/seed_$SEED/checkpoint_curves.csv" "$REMOTE/seed_$SEED/resource_usage.txt" "$DIR/"
done
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_120h_continuation.analyse \
  --source "$RESULTS" --output "$RESULTS/aggregate_summary.json"
```
