# Experiment 35: continue the five Experiment 34 seeds to 72 active hours

Continue the completed paper-derived Leduc Deep CFR cohort
`exp34-paper-fhp-five-seeds-20261212-010452` from its full learner states.
The five seeds are **1234, 2025, 31415, 27182 and 16180**. Each gets its own
concurrent **`n2-standard-4` VM: 4 vCPUs, 16 GB RAM, four training threads,
no GPU, and a 200 GB disk**, in **`praxis-citron-391817` / `us-central1`**.

The primary question is whether the reference's improvement continues beyond
36 active hours and whether its later trajectory begins to flatten. The
completed cohort improved in all five seeds between 24 and 36 hours, with mean
exploitability falling from 0.14169 to 0.10540. Convergence is not assumed.

## Scientific and execution contract

- Resume all five seeds to **72 cumulative active hours**, stopping after the
  first full outer iteration crossing that target. This adds approximately
  36 hours: the parent endpoints already overshot 36 slightly (36.07–36.37 h).
- Active time remains **traversal plus advantage fitting**. Average-policy
  fitting, evaluation, persistence and transfers remain outside that budget.
  Based on the first stage, allow approximately **another 54 elapsed hours**
  with the five VMs running concurrently, plus setup/transfers. This is an
  estimate, not a completion-time guarantee. Each task has a 96-hour wall limit.
- Preserve the original learner at Git revision
  `e14d4e20bade24981d9569a0f685f568b1df878f`, its source hashes, Python 3.11.2,
  and the complete original dependency lock (including PyTorch 2.15.0+cpu and
  OpenSpiel 2.0.2). Workers verify these before training.
- Preserve the 256-wide structured network, 10,000 traversals per player,
  fresh advantage weights/Adam state, 4,000 fitting updates, batch size 10,000,
  40-million-record reservoirs, weighting and action-selection rules.
- Restore both advantage networks, optimisers, reservoirs and stream counters,
  RNG state, iteration/node counters, accumulated clocks and recording schedule.
  Every production training invocation uses the unchanged learner's `--resume`.
- Retain fresh average-policy extraction at the original half-hour boundaries,
  exact NashConv/2 evaluation, and full checkpoints every two active hours.
  No new evaluations are inserted into the learner. Reporting at 48, 60, 66
  and 72 hours selects the first existing checkpoint crossing each boundary.

## Parent identity and output preservation

`parent_manifest.json` pins each seed's final `checkpoints/latest.pt` to the
GCS object generation verified when this experiment was created. It records
the object size and MD5 checksum, endpoint coordinates and SHA-256 hashes of
the downloaded parent metadata. The five full checkpoints are approximately
329–388 MB each. A worker rejects changed metadata, wrong seeds, smoke states,
incorrect budgets, source drift, or a checkpoint inconsistent with the analysed
36-hour endpoint.

The continuation writes to a **new `exp35-...` prefix**. It never writes into
the parent prefix. Workers copy the parent's policy and metric history while
excluding the old checkpoint directory, then download one explicitly versioned
full checkpoint. The imported checkpoint is retained as `checkpoints/end_36h.pt`;
atomic replacement of `latest.pt` leaves it intact. Original metadata and
timings are also retained under `parent_reference/`.

The worker itself is embedded in the generated Batch JSON and runs outside the
original source checkout. Training code is unchanged. Learner-generated files
therefore retain experiment ID 31; `cohort.json`, `cloud_run_claim.json`,
`continuation_origin.json` and `analysis/continuation_summary.json` identify
Experiment 35 and its Experiment 34 parent. This is paired continuation of the
same five development seeds, not five additional independent replicates.

## Prepare and launch

From this repository root, with `gcloud` authenticated:

```bash
RUN_ID="exp35-paper-fhp72h-$(date -u +%Y%m%d-%H%M%S)"

python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation.run \
  --run-id "$RUN_ID" \
  --output "outputs/$RUN_ID/job.json"

gcloud batch jobs submit "$RUN_ID" \
  --project praxis-citron-391817 \
  --location us-central1 \
  --config "outputs/$RUN_ID/job.json"

gcloud batch jobs describe "$RUN_ID" \
  --project praxis-citron-391817 \
  --location us-central1 \
  --format='yaml(status.state,status.taskGroups)'
```

The Python command only prepares the job. The separate `gcloud ... submit`
command launches it. Initial continuation always requires all five seeds.
`taskCount=5`, `parallelism=5` and `taskCountPerNode=1` give one VM per seed;
there are no automatic task retries. Existing destination claims cannot be
silently overwritten. Training, reporting and upload failures propagate to
the Batch task's exit status.

The existing original source commit is already remote; the generated job embeds
the new continuation infrastructure. It does not depend on mutable remote HEAD.
Keep the generated JSON alongside the experiment records.

## Recovery

Only after the failed/stopped continuation has released its workers, prepare
a new Batch job with `--resume`, the **same Experiment 35 run ID**, and optionally
the unfinished seed subset. The Batch job name must be new; its output prefix
remains the original Experiment 35 run ID.

```bash
# Set RUN_ID to the existing Experiment 35 output run, not its Experiment 34 parent.
python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation.run \
  --run-id "$RUN_ID" --resume --seeds 2025,16180 \
  --output "outputs/$RUN_ID/recovery.json"

gcloud batch jobs submit "${RUN_ID}-r1" \
  --project praxis-citron-391817 --location us-central1 \
  --config "outputs/$RUN_ID/recovery.json"
```

Recovery restores the continuation's latest full checkpoint and retains the
72-hour cumulative target. It verifies the matching fork, seed, hardware and
source manifest. Already completed 72-hour states are rejected rather than
silently repeating a completed training task. If training completed but the
post-processing/upload failed, recover the files and run `worker.py report`
without retraining. A policy-only snapshot cannot resume the learner.

## Outputs and analysis

The original checkpoints, curves, iteration timings and policy artifacts remain
available. `resource_usage.txt` measures the most recent continuation process;
the parent process timing is preserved under `parent_reference/`. Cumulative
training clocks include the parent stage. The continuation summary reports
additional active time and policy-fitting time by subtracting the parent totals.

The worker adds `analysis/continuation_summary.json` after successful training.
It checks exact metric identities, monotone checkpoint coordinates, completion
at 72 hours and preservation of the original 36-hour policy. The primary outcome
is final scheduled exploitability; no policy is selected by its best observed
score. Summarise the five seeds with mean and one SE, paired 36-to-72-hour changes,
and late 60-to-72 and 66-to-72 changes with 95% t intervals (four degrees of
freedom). Inspect the full late trajectories as well: an interval including
zero does not establish convergence.

Download the small per-seed summaries and curves, then aggregate:

```bash
RESULTS="outputs/$RUN_ID-results"
REMOTE="gs://praxis-citron-391817-leduc-poker-results/$RUN_ID"
for SEED in 1234 2025 31415 27182 16180; do
  mkdir -p "$RESULTS/seed_$SEED/analysis"
  gcloud storage cp \
    "$REMOTE/seed_$SEED/analysis/continuation_summary.json" \
    "$RESULTS/seed_$SEED/analysis/continuation_summary.json"
  gcloud storage cp "$REMOTE/seed_$SEED/checkpoint_curves.csv" \
    "$RESULTS/seed_$SEED/checkpoint_curves.csv"
done

python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_72h_continuation.analyse \
  --source "$RESULTS" --output "$RESULTS/aggregate.json"
```

Compare all five endpoints, actual training nodes and both active/total fitting
time. A comparison with Experiment 33 is a comparison of completed systems with
different learning configurations and budgets, not an equal-compute ablation.

## Validation

`tests/test_paper_fhp_continuation.py` checks the resource and seed mapping,
shell generation, immutable parent import, checksums and endpoint identity,
recovery claims, metric reporting and all-five-seed aggregation. A reduced-cost
smoke test runs the exact original committed trainer, copies its full state to
a separate output directory, and resumes with a larger cumulative target.
Existing reference-runtime and learner-resume tests remain applicable. Local
smokes validate execution under the local test runtime; production workers
separately enforce the original Linux dependency lock before training.
