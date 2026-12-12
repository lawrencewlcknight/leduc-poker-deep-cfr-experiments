# Experiment 33: selected Deep CFR over 36 hours per seed

Extend the **Experiment 26 selected configuration** to 36 recorded learner
hours for each of seeds **1234, 2025, 31415, 27182, 16180**. The original archive
contains no full learner/replay checkpoints. These are fresh long-budget runs
of the same configuration, not resumptions from the July trajectories. This is
development evidence using the same seed labels, not a held-out confirmation.

## Configuration and interpretation

The configuration is inherited directly from Experiment 26's selected arm:
320 traversals/player/iteration; warm-started residual LayerNorm centred
advantage networks (eight width-32 layers); a two-layer width-32 policy;
200 advantage updates/player; advantage batch 2048; policy batch 1024;
200 policy updates every 10 iterations; constant learning rate 0.004;
standardised, unclipped targets; uniform replay/policy-sample weighting;
three replay reservoirs of capacity five million each.

Following the 12 December 2026 failure on 16 GB workers, Experiment 33 uses the
existing compact replay backend. This changes storage from Python objects to
contiguous arrays; it does not reduce capacity or change reservoir selection,
minibatch sampling, target precision or learner updates. Leduc's information
states are exactly representable in float32, and the stored regret and strategy
targets were already float32. All three full buffers have 2,040,000,000 bytes
(about 1.90 GiB) of array payload, versus roughly 17 GiB of Python object payload
before allocator, training and checkpoint overhead. These are storage figures,
not measured peak process memory. Five-seed equivalence tests compare weights,
optimizer state, RNG, training counters and every retained record after 100
reduced-cost iterations, including reservoir replacement.

Storage efficiency can change training throughput. Report iterations, nodes and
actual training time when comparing this run with the historical implementation.

The policy fits and exact diagnostic evaluations retain their original
10-/25-iteration schedules. Training proceeds in 50-iteration blocks, the
least common multiple of those schedules. Each block end is already a normal
fit and evaluation boundary, so calling `solve` in blocks does not add policy
fits or change diagnostic random draws. An equivalence test compares all
weights, optimizers, replay contents and RNG state against uninterrupted
training, including a save/reload between blocks. The learning rate is constant;
the shorter internal loop length does not alter a horizon-dependent schedule.

The stopping budget is **36 cumulative hours inside the solver**, including
normal policy fitting and the original diagnostics. Additional snapshot writes,
full checkpoint saves, uploads and installation are outside that clock. Stop
at the first complete 50-iteration block crossing the budget. Actual time can
overshoot by one block. Five concurrent VMs avoid serialising 180 learner hours;
total elapsed time is around 36 hours plus setup, checkpointing and uploads,
not a guarantee of completion exactly 36 hours after submission. The job has
a 44-hour safety timeout and no automatic retries.

This clock differs from Experiment 31, which excludes all policy fitting from
its 36 active hours. Compare both actual time and training nodes and disclose
that distinction; do not label the comparison equal total compute.

Primary outcome: exact final average-policy exploitability (NashConv/2, native
Leduc payoff units), summarised as mean and standard error across five seeds.
Report the 12-, 24-, and 36-hour trajectories, the late-window behaviour, and
the original 1050-iteration / approximately 15-million-node comparison too.
Use actual coordinates, distinguish minima from endpoints, and do not select
a new configuration using these outcomes. A plateau is not assumed in advance.

## Outputs and restart

- `checkpoint_curves.csv`: exact metrics every 25 iterations, actual nodes/time,
  policy-fit count and policy age. At iterations ending in 25, the policy is
  five iterations old, as in the historical experiment; block endpoints are fresh.
- `snapshots/`: portable policy weights at half-hour boundaries (first eligible
  block), iteration 1050, the first block crossing 15 million nodes, and endpoint.
- `policy_inventory.json`: actual coordinates and reasons for each saved policy.
- `checkpoints/latest.pt`: atomically replaced full networks, Adam states, three
  replay buffers with stream counters, RNG, cumulative clock and recording state.
  Saved initially, every six learner hours and at final/pilot stop.
- `training_summary.json`, `experiment_metadata.json`: completion status,
  configuration, version/source hashes, seed, actual budget and exact metrics.
- `environment_requirements.txt`, `experiment33_source_manifest.json`: cloud
  dependency lock and immutable source provenance.
- `resource_usage.txt`: cloud worker's GNU `time -v` report, written when the
  trainer exits and uploaded by the exit handler. Includes maximum resident set
  size in KiB and elapsed/CPU time. This measures the timed training process,
  including checkpoint creation; it is not a whole-VM memory measurement.
- `memory_usage.jsonl`: process RSS, process peak RSS, and VM available/total
  memory in KiB, sampled every 30 seconds by the Linux training CLI, including
  during checkpoint creation. Each sample is flushed and sent to Cloud Logging;
  the file is also uploaded at the usual progress syncs. Unlike the exit-only
  report, observations are available before a process/VM failure.

`--resume` requires the same seed, source, runtime and configuration, restores
the entire learner, and treats `--training-hours` as a cumulative target.
Download the full seed directory and use its recorded environment. Metrics
beyond the last retained full checkpoint are replaced by the restored history.
A pilot reports `pilot_complete`, never completion of the 36-hour study.

```bash
python -m experiments.leduc_poker.deep_cfr_selected_36h.run \
  --output-dir outputs/exp33-smoke --seed 1234 --smoke --max-blocks 3

python -m experiments.leduc_poker.deep_cfr_selected_36h.run \
  --output-dir outputs/exp33-seed1234 --seed 1234 --training-hours 36

python -m experiments.leduc_poker.deep_cfr_selected_36h.run \
  --output-dir outputs/exp33-seed1234 --seed 1234 --training-hours 72 --resume
```

## Cloud execution

`gcp/deep_cfr_selected_36h_batch.py` prepares a source archive based on committed
HEAD plus only this experiment's new files. Unrelated local modifications are
excluded. SHA256 verification binds every worker to that archive. The cloud
bootstrap pins PyTorch 2.8.0 and OpenSpiel 1.6.3 to the versions recorded by
Experiment 26 (CPU wheels here), saves the complete resolved environment, and
runs the equivalence/restart tests before training.

Production uses one Google Batch task group: **taskCount=5, parallelism=5,
taskCountPerNode=1**, giving five separate standard-provisioned `n2-standard-4`
VMs (4 vCPUs, 16 GB RAM, 200 GB disk each) in `us-central1`, project
`praxis-citron-391817`. The default worker identity is
`leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com`, and
artifacts use `gs://praxis-citron-391817-leduc-poker-results`.
Each task requests 4,000 CPU milli and 16,000 MiB; PyTorch, OpenMP and MKL use
four threads. The five VMs provide 20 vCPUs and 80 GB RAM in total. The learner
configuration, replay capacities, 36-hour solver-time budget and recording
schedule are unchanged. Compact replay and periodic memory observations address
the memory-capacity problem identified in the failed 16 GB run.
Each task exclusively claims its seed prefix; existing runs cannot silently
be overwritten. Bootstrap and upload errors propagate as failures.

The builder only prepares files; source upload and `gcloud batch jobs submit`
are explicit deployment actions. Smoke/pilot modes have one task and separate
output prefixes. Check the smoke job before submitting production.

The previous Experiment 33 jobs were cancelled and deleted, including the
queued Praxis job `exp33-selected36h-20261211-235830-train`. The revised resource
configuration does not submit a replacement. The later job
`exp33-selected36h-20261212-010452-train` failed after roughly 5.5–5.8 recorded
training hours per seed: all five VMs stopped reporting to Batch (exit 50002).
Memory exhaustion is the leading diagnosis given the replay footprint, but no
OOM event or RAM time series was retained. Its five uploaded full checkpoints
are the initial untrained states, and the exit-only memory reports are empty.
Keep its partial curves and policy snapshots as diagnostic evidence; restart
all five seeds under a new run ID with this revision. See the
[failure analysis](failure_20261212.md) for evidence and limits.

To launch a fresh five-seed run from
the repository root with an authenticated `gcloud` session:

```bash
PROJECT=praxis-citron-391817
REGION=us-central1
RUN_ID="exp33-selected36h-$(date -u +%Y%m%d-%H%M%S)"
RUN_DIR="outputs/$RUN_ID"
REMOTE="gs://$PROJECT-leduc-poker-results/$RUN_ID"

python3 gcp/deep_cfr_selected_36h_batch.py \
  --kind train \
  --source-archive "$RUN_DIR/source.tar.gz" \
  --source-uri "$REMOTE/source/source.tar.gz" \
  --output-uri "$REMOTE/train" \
  --service-account "leduc-experiment-runner@$PROJECT.iam.gserviceaccount.com" \
  --region "$REGION" \
  --output "$RUN_DIR/train.json"

gcloud storage cp --if-generation-match=0 \
  "$RUN_DIR/source.tar.gz" "$REMOTE/source/source.tar.gz"

gcloud batch jobs submit "$RUN_ID-train" \
  --project "$PROJECT" --location "$REGION" \
  --config "$RUN_DIR/train.json"

gcloud batch jobs describe "$RUN_ID-train" \
  --project "$PROJECT" --location "$REGION" \
  --format='json(status.state,status.taskGroups.group0.counts)'
```
