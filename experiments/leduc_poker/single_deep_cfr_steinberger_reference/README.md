# Experiment 32: Steinberger's released SD-CFR Leduc recipe on OpenSpiel

This reference experiment restores the learner, network and
historical-policy semantics of Eric Steinberger's released Leduc SD-CFR code.
It uses a dedicated implementation and OpenSpiel game adapter; earlier
experiments remain independent. It is an author-configuration port, not a
bitwise rerun of the original PokerRL execution environment.

The default study uses five established comparison seeds: **1234, 2025, 31415,
27182 and 16180**, each trained for **36 active training hours**, matching
Experiment 31. There is no default iteration limit. Training stops at the first
complete two-player iteration after the time budget is reached, so the recorded
active duration may slightly exceed 36 hours. The study duration is our choice:
the author's `paper_experiment_leduc_exploitability.py` passes
`n_iterations=None`, invoking the driver's practical 10-million-iteration
fallback rather than specifying a training-time budget. One outer iteration
updates both players; the alternating-player-update axis is twice that count.

## Sources and attribution

- Steinberger (2019), [Single Deep Counterfactual Regret Minimization](https://arxiv.org/abs/1901.07621).
- [Deep-CFR at `2e664ebb`](https://github.com/EricSteinberger/Deep-CFR/tree/2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5), particularly `paper_experiment_leduc_exploitability.py`, `TrainingProfile.py`, `MultiOutcomeSampler.py`, the advantage reservoir, strategy buffer and learner/parameter-server workers.
- [PokerRL at `e02ea667`](https://github.com/EricSteinberger/PokerRL/tree/e02ea667061b96912e424231da071b6f20a262f7), particularly `MainPokerModuleFLAT`, `DuelingQNet`, the weighted loss and `StandardLeduc` observations.

Both upstream repositories use Eric Steinberger's 2019 MIT license. Copyright
and permission notices for adapted code are retained in the repository's
`THIRD_PARTY_NOTICES.md`. The experiment records complete commit identifiers,
local source hashes and runtime versions. These pins identify the inspected
releases; they do not assert that the author's original published results used
these exact repository heads.

## Registered learner and preserved semantics

| Component | Setting |
| --- | --- |
| Game | Default two-player OpenSpiel Leduc; adapted PokerRL observable input |
| Traversals | 1,500 per player per outer iteration |
| Advantage fitting | 750 gradient updates per player; minibatches of 2,048 |
| Replay | One million records per player; author's reservoir acceptance and sample weighting |
| Network | Author flat feedforward body, width 64, final normalization, dueling value/advantage head; 16,900 parameters per player |
| Optimizer | Author-era Adam update, LR 0.001, gradient norm clipping at 10 |
| Initialization | Warm network weights; fresh optimizer moments at every fit |
| Targets | Author reward scaling and multi-outcome regret scaling; no thesis target standardization |
| Regret matching | Positive legal regrets; highest raw legal regret when none is positive |
| Output policy | Every post-fit historical network retained; one-based linear iteration weighting |
| Evaluation | Exact own-reach-weighted behavioural mixture; no average-policy network fitting |
| Default execution | CPU, one PyTorch thread per learner; seeds independent |

The OpenSpiel adapter changes the simulator, chance/random-number streams and
observation construction. The port omits unused Deep CFR average-network
training and distributed worker scaffolding. It preserves the released learner
rules, including its reservoir acceptance behavior. Checkpoint loading preserves
the original one-based historical weights and replay's last accepted iteration;
these deliberate fixes prevent the upstream save/load omissions from changing
a resumed experiment. `experiment_metadata.json` records these fidelity limits.

## Recording and interpretation

Exact policies are recorded at the first completed iteration crossing each
**30 active minutes**, and at node counts
100,000; 250,000; 500,000; 1m; 2m; 5m; 10m; and 15m. The first iteration and
final or controlled pilot stop are also recorded. One row lists every crossed
boundary when a long iteration crosses several; no interpolated policy is
invented. Plot the actual iteration, `alternating_player_updates`,
`nodes_touched` and `training_hours` coordinates. The 12/24/36-hour and 15m-node
crossings remain flagged for earlier-experiment comparisons. Evaluation every
15 iterations is disabled for this longer study: rebuilding the complete
historical mixture that frequently would add substantial evaluation overhead.
This recording choice does not change the learner or its historical policy.

Active time includes training traversals, advantage fitting and archive capture.
Mixture reconstruction, exact evaluation, persistence and upload have separate
clocks. `policy_fitting_seconds` is zero and `total_training_seconds` equals
active training time, retaining compatible comparison fields. Equal active
time does not imply equal total compute cost. Nodes count recursive training
visits, including OpenSpiel chance and terminal states, and are not assumed
equal to PokerRL's implicit dealing or another algorithm's node counter.

The metrics are OpenSpiel `nash_conv`, `exploitability = nash_conv / 2`, and
player-0 average-policy self-play value in native Leduc payoff units (antes per
game). `exploitability_milliantes_per_game` is 1,000 times exploitability for
the author's mA/g presentation. A factor-of-two NashConv convention and the
outer-versus-alternating iteration convention must be aligned before comparing
published plots. Report all five seeds; do not choose the best seed or checkpoint.

## Training, pilots and continuation

```bash
# Tiny smoke, preserving the width-64 topology.
python -m experiments.leduc_poker.single_deep_cfr_steinberger_reference.run train \
  --smoke --seed 1234 --output-dir outputs/exp32_smoke

# Five seeds sequentially, each with its own 36-active-hour budget and checkpoints.
python -m experiments.leduc_poker.single_deep_cfr_steinberger_reference.run train \
  --output-dir outputs/exp32_reference

# A full-recipe pilot in a separate directory, stopping after 3 outer iterations.
python -m experiments.leduc_poker.single_deep_cfr_steinberger_reference.run train \
  --seed 1234 --output-dir outputs/exp32_pilot --max-iterations 3

# Continue the same five runs to 72 cumulative active training hours.
python -m experiments.leduc_poker.single_deep_cfr_steinberger_reference.run train \
  --output-dir outputs/exp32_reference --resume --training-hours 72
```

`--seed` selects one run, saved directly in the requested directory. `--seeds`
accepts a comma-separated list; several runs use `seed_<seed>/` subdirectories.
For a single-seed resume from a multiseed directory, point directly to its seed
subdirectory. `--training-hours` is cumulative: extending from 36 to 72 requests
36 additional active hours. `--max-iterations` (also accepted as `--iterations`)
is an optional cumulative **pilot cap**, not a successful completion criterion.
An early iteration stop reports `iteration_limit_reached`; only reaching the
requested active-hour budget reports `complete`. Resume without the pilot cap
to continue. Smoke data is labelled and cannot be resumed under production
settings. Smoke defaults use a tiny time budget and at most two iterations.

Each production seed receives 36 active training hours. Evaluation, saving,
installation and upload add to elapsed wall time. Five sequential seeds require
180 active hours in total; five independent cloud tasks can train concurrently.
The earlier short timing pilot does not determine this study's stopping point.

## Saved state and comparisons

Full training checkpoints are saved initially, every two active hours at a
complete outer boundary, and at every final or controlled pilot stop. They
include both networks, all replay rows and counters, all historical networks,
training counters, RNG state, clocks and recording progress. Fresh optimizer
state is part of the next fit's defined behavior, so no live optimizer moments
exist to retain at this boundary. Interrupted iterations are never resumed
partway. Resume requires the recorded learner/adapter/evaluator source hashes,
runtime versions, seed, device type, configuration and recording schedule.
Compatible hardware remains necessary for numerical reproducibility.

| Output | Contents |
| --- | --- |
| `experiment_metadata.json`, `experiment.log` | Scientific configuration, stopping provenance, source/runtime metadata, progress |
| `analysis/checkpoint_metrics.csv` and `.json`, `checkpoint_curves.csv` | Exact curves, actual coordinates, crossed boundaries and table hashes |
| `multiseed_curves.npz` | Numeric single-seed curves in each run directory |
| `analysis/iteration_metrics.csv` | Traversal/fitting timing, update counts, replay and archive sizes |
| `analysis/training_summary.json`, `seed_summary.csv` | Final or pilot status and aggregate timing |
| `policy_tables/seed_<seed>_iter_<iteration>.json` | Exact complete behavioural mixture, portable across experiment comparison tools |
| `archives/seed_<seed>_iter_<iteration>.pt` | Final/pilot historical-network archive, without replay |
| `checkpoints/latest.pt`, `latest.json` | Atomic complete resumable state and coordinate manifest |
| `checkpoints/seed_<seed>_iter_<iteration>_full.pt`, `end_36h.pt` | Retained endpoint state and completed-hour-target alias |

The policy table has the same schema as Experiment 31. Exact seat-balanced
crossplay accepts these tables and older compatible `LoadedPolicy` snapshots:

```bash
python -m experiments.leduc_poker.single_deep_cfr_steinberger_reference.run compare \
  --candidate outputs/exp32_reference/seed_1234/policy_tables/seed_1234_iter_ITERATION.json \
  --opponent PATH_TO_EARLIER_POLICY_TABLE_OR_COMPATIBLE_SNAPSHOT \
  --output outputs/exp32_reference/seed_1234/analysis/head_to_head.json
```

Repeat `--opponent` for more comparisons. A full training checkpoint is not a
policy-table input. Match seeds and actual iteration/time/node coordinates,
and report different training, evaluation, tuning and total-cost budgets.

## Cloud preparation

The launch wrapper defaults to project `praxis-citron-391817`, region
`us-central1`, output bucket `gs://praxis-citron-391817-leduc-poker-results`,
and service account `leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com`.
VM placement is explicitly restricted to the selected region. The existing
output bucket is in `europe-west1`; selecting `us-central1` moves compute only.
Environment variables can override these defaults. When selecting another
project, supply its service account explicitly.

From the repository root, configure a fresh production run. Explicit settings
avoid inheriting an older project's environment or a pilot iteration limit:

```bash
export PROJECT_ID="praxis-citron-391817"
export REGION="us-central1"
export BUCKET="gs://praxis-citron-391817-leduc-poker-results"
export SA_EMAIL="leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com"
export RUN_ID="exp32-reference-$(date -u '+%Y%m%d-%H%M%S')"
export REPO_REF="$(git rev-parse HEAD)"  # Must already be pushed.
export SEEDS="1234,2025,31415,27182,16180"
export PARALLELISM=5 TRAINING_HOURS=36 MAX_WALL_HOURS=96
unset MAX_ITERATIONS ITERATIONS JOB_ID JOB_JSON
./gcp/run_single_deep_cfr_steinberger_reference.sh dry-run

# Submit the five-seed production job, then inspect its status.
./gcp/run_single_deep_cfr_steinberger_reference.sh run
./gcp/run_single_deep_cfr_steinberger_reference.sh status
```

The new project's service accounts and permissions were provisioned separately.
The rerunnable setup and reviewed account inventory are versioned under
`gcp/cloud_setup/`. Run `python3 gcp/cloud_setup/setup_experiment_accounts.py
--verify` to inspect the live configuration. With no flags the script prints
its plan; `--apply` creates missing accounts and adds the specified grants.
It does not submit experiments or create service-account keys.

The job builder generates JSON and never submits a job. Its defaults are five
independent standard-provisioned `n2-standard-8` VMs (one per seed), each with
eight vCPUs, 32 GB RAM, a 200 GB balanced boot disk, and **one** PyTorch thread.
The extra allocated cores do not change the learner or imply an eightfold
speedup. This is an initial resource choice pending a target-VM timing pilot.

```bash
python gcp/single_deep_cfr_steinberger_reference_batch.py \
  --output /tmp/exp32_train.json --repo-ref FULL_PUSHED_COMMIT_SHA \
  --run-id exp32-reference --region us-central1 \
  --bucket-root gs://praxis-citron-391817-leduc-poker-results \
  --service-account leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com
```

A full 40-character pushed source SHA is required. `--parallelism` limits
concurrent VMs; `--seeds` selects seed tasks. `--kind smoke` sets two tiny
iterations; `--max-iterations 3` retains the full recipe for a pilot.
The default 96-hour wall-time ceiling is a timeout including setup, evaluation
and I/O, **not** a training budget or runtime estimate. Choose a suitable ceiling
after a pilot. Automatic task retries are disabled.

The shell wrapper defaults to `dry-run`; `run`, `resume` and `smoke-cloud`
explicitly submit the generated job. It reads `PROJECT_ID`, `REGION`, `RUN_ID`,
`BUCKET`, `SA_EMAIL`, `REPO_REF`, and optional `SEEDS`, `ITERATIONS`,
`PARALLELISM`, `MAX_ITERATIONS`, `TRAINING_HOURS`, `MAX_WALL_HOURS` and `JOB_ID`.
Use a separate run ID for smoke and pilots. Production jobs pass
`--training-hours 36` and no iteration cap. The cloud JSON builder does not launch VMs.

Outputs live at `<bucket-root>/<run-id>/seed_<seed>/`. A fresh task atomically
claims that prefix and refuses reuse. Uploads are synchronous at saved full
checkpoint generations and on exit; failures propagate. Resume with the same
run ID, seed and source SHA plus `--resume --training-hours NEW_CUMULATIVE_HOURS`:
the job downloads `latest.pt` and the saved dependency lock before installing
dependencies, then restores the complete learner. Missing locks fail explicitly. Legacy iteration-budget runner checkpoints are
rejected by the changed checkpoint schema rather than silently reinterpreted.
The service account must have the usual Batch execution and bucket access;
the wrapper does not change IAM permissions.

## Validation

Run the local algorithm, adapter, checkpoint and cloud-contract tests with:

```bash
python -m pytest -q tests/test_steinberger_core.py tests/test_steinberger_leduc.py \
  tests/test_steinberger_sd_cfr.py tests/test_steinberger_experiment.py \
  tests/test_steinberger_traversal_oracle.py
```

For independent comparisons against the pinned upstream source trees, set
`STEINBERGER_POKERRL_ROOT` to the PokerRL checkout and
`STEINBERGER_DEEP_CFR_ROOT` to the Deep-CFR checkout before running the tests:

```bash
STEINBERGER_POKERRL_ROOT=/absolute/path/to/pinned/PokerRL \
STEINBERGER_DEEP_CFR_ROOT=/absolute/path/to/pinned/Deep-CFR \
python -m pytest -q -rs tests/test_steinberger_core.py tests/test_steinberger_leduc.py \
  tests/test_steinberger_sd_cfr.py tests/test_steinberger_experiment.py \
  tests/test_steinberger_traversal_oracle.py
```

The checks cover all 936 Leduc information-state inputs against native PokerRL,
native network forward and gradient parity, author sampler traversal/replay
parity, and exact restart equivalence. The sampler oracle checks 720 cases
(120 ordered deals, two traversers and three opponent-action streams), with
3,600 replay rows: features, order and iteration labels match exactly; regret
targets agree to float32 precision (largest observed absolute difference
2.384e-7). These are component checks at the pinned releases, not performance
results from a completed production training study.

The ordinary suite does not download upstream repositories or launch cloud
jobs. Inspect skip reports (`pytest -rs`) to distinguish source-oracle checks
from the tests that ran without upstream checkouts. Use the exact commits
listed above; these checks validate individual components and the game adapter,
not identical end-to-end random-number streams across simulators.
