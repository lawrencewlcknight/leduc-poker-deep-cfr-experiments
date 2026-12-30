# Experiment 39. Selecting the Leduc SD-CFR policy by direct play

Which of the three 36-hour configurations earns the highest expected return
against the other two? The primary contrast is Experiment 29 against 30.
The comparisons with Experiment 32 measure how each adaptation fares against
the OpenSpiel port of Steinberger's released configuration.

| Experiment | Traversals and fitting steps per player per iteration | Historical weights | Mean exploitability |
|---|---|---|---:|
| 29 | 320 and 200 | Uniform | 0.04755 |
| 30 | 1,500 and 750 | Uniform | 0.04716 |
| 32 | 1,500 and 750, Steinberger reference | Linear | 0.05794 |

All three use the first completed iteration at the 36-hour active-training
threshold for seeds 1234, 2025, 31415, 27182 and 16180. The five seeds contribute
equally. Each configuration plays the other two with all 25 combinations of
seed, giving 75 pairings and 150 seat assignments. As in Deep CFR Experiment 27,
OpenSpiel computes the expected return exactly over the game tree. There is no
sampled hand count and no further training.

## Inputs and checks

`sources.json` freezes the object generation, size, SHA-256, elapsed training
seconds, iteration, nodes, weighting and expected exploitability for each
policy. For 29 and 30 these come from the training records and the
`time_36h` entries in `analysis/endpoint_seed_metrics.csv`. For 32 they
come from the `is_36h_endpoint` rows in each seed's
`analysis/checkpoint_metrics.csv`.

The worker verifies the checksum before loading any archive. It reconstructs
29 and 30 using the original uniform mixture weighted by the player's own
reach probability at each information set. For 32 the saved policy table
already incorporates iteration weighting. All 15 tables are checked for
complete coverage, legal actions, normalisation and agreement with the
original exact exploitability to within 0.000001 antes per hand. Any failure
stops the comparison.

## Prepare and run

Run the following commands from the root of the Leduc Deep CFR repository.
The generator builds a self-contained job from the local evaluator and its
dependencies. It does not submit a job or require a Git checkout on the VM.
The last command in the block starts one paid Google Batch task.

```bash
(
  set -eu
  PROJECT=praxis-citron-391817
  BUCKET="gs://$PROJECT-leduc-poker-results"
  RUN_ID="exp39-sdcfr-h2h-$(date -u +%Y%m%d-%H%M%S)"
  echo "$RUN_ID"
  python3 gcp/single_deep_cfr_head_to_head_batch.py \
    --run-id "$RUN_ID" --output "outputs/$RUN_ID/job.json"
  LOCATION=$(gcloud storage buckets describe "$BUCKET" --project="$PROJECT" \
    --format='value(location,location_type)')
  [[ "$LOCATION" == $'EUROPE-WEST1\tregion' ]] || exit 1
  gcloud batch jobs submit "$RUN_ID" --project="$PROJECT" --location=us-central1 \
    --config="outputs/$RUN_ID/job.json"
)
```

The job uses one standard `n2-standard-8` (8 vCPUs, 32 GB RAM, 60 GB
balanced disk) with three parallel reconstruction processes, one PyTorch
thread each. It reads about 8.08 GB from the regional results bucket in
`europe-west1` and writes to a fresh prefix in that bucket. The job has
a three-hour limit and no automatic paid retries. Use a new run ID after a
failure. The source archive and its digest are retained alongside the results.

Allow about 25–40 minutes from VM startup, plus any queueing. Earlier
evaluation workers for experiments 29 and 30 took 103 minutes in aggregate
for two weighting rules and 73 checkpoints per seed, excluding archive
loading. This run reconstructs one weighting and one endpoint per archive.
It still visits every historical network. Loading, environment setup,
transfers and CPU contention contribute to the estimate.

## Reading the results

The `SUCCESS` object under the run ID is written after the analysis and policy
tables have uploaded. To download only analytical results, set `RUN_ID` to the
submitted job ID in the current shell and run

```bash
(
  set -eu
  REMOTE="gs://praxis-citron-391817-leduc-poker-results/${RUN_ID:?Set RUN_ID first}"
  gcloud storage ls "$REMOTE/SUCCESS"
  mkdir -p "outputs/$RUN_ID/analysis"
  gcloud storage rsync --recursive "$REMOTE/analysis" "outputs/$RUN_ID/analysis"
)
```

- `policy_checks.csv` records each seed's original and reconstructed
  exploitability, policy hash, iteration and preparation time.
- `head_to_head.csv` gives both seat returns from A's perspective and their
  average in antes per hand. Positive values favour A. The two seats use
  the same pair of policy tables.
- `pairwise_summary.csv` gives mean returns over all 25 pairings, win counts
  and the five matched-seed mean as a sensitivity check. Wins count positive
  expected returns for a pairing, not individual hands.
- `standings.csv` ranks the configurations by mean expected return with equal
  weight on each opponent. A head-to-head winner can still earn a lower
  overall return if it performs poorly against the third configuration.
- `summary.json` records the evaluation method, counts, versions, timings
  and results. The `policy_tables/` folder outside `analysis/` retains the
  exact policies for later comparisons.

Pointwise 95% intervals describe variation across training seeds. The
analysis enumerates all 3,125 ordered bootstrap draws of five seed labels
with replacement. Each draw uses the same labels for all three methods and
both axes of every payoff matrix, preserving reuse of the same policies.
With five seeds the intervals are descriptive. Examine the pairwise
returns and their uncertainty alongside the rankings and exploitability.

## Local checks

Run `python3 -m pytest -q tests/test_single_deep_cfr_head_to_head.py`
in the project environment. For local evaluation with an existing cache,
run the following command with a fresh output directory.

```bash
python3 -m experiments.leduc_poker.single_deep_cfr_head_to_head.run \
  --inputs outputs/exp39-inputs --output outputs/exp39-results --workers 1
```

The cache has one folder per experiment (`exp29`, `exp30`, `exp32`) with
the original object filenames. Adding `--fetch` downloads missing inputs
from Google Cloud Storage and can incur transfer charges.
