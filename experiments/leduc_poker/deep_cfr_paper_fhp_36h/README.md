# Experiment 31: published FHP Deep CFR configuration applied to Leduc

This experiment asks whether conventional Deep CFR learns a strong Leduc
average policy when given the network and substantial fitting budget described
in Brown et al.'s original Deep CFR paper. It establishes a reference before
comparing the smaller networks and other adaptations studied in this repository.
It is **not SD-CFR** and does not change the existing experiments.
This is a retrospective validation study added after the earlier Leduc studies;
its results should be described in that context.

The experiment transfers the published **flop Hold'em poker (FHP)** recipe to
OpenSpiel's two-player `leduc_poker`. The paper does not report a neural Deep CFR
Leduc result that this run can reproduce. Its FHP exploitability numbers must
therefore not be used as numerical Leduc targets. The implementation follows
the published algorithm and printed network code; it is not the original
authors' complete trainer.

Sources:

- Brown, Lerer, Gross and Sandholm (2019), [Deep Counterfactual Regret Minimization](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf).
- [Supplementary material](https://proceedings.mlr.press/v97/brown19b/brown19b-supp.pdf), particularly the network code in Appendix C.

## Registered training specification

| Component | Configuration |
| --- | --- |
| Game | Default two-player OpenSpiel Leduc poker |
| Initial seed | 1234; each additional seed is a separate process or VM |
| Initial budget | 36 cumulative active training hours |
| Traversal | External sampling; 10,000 traversals per player per outer iteration |
| Advantage networks | One per player; fresh network weights and Adam state at every player update |
| Architecture | Appendix C card and betting branches, residual connections, final feature normalization, width 256 |
| Advantage fitting | 4,000 gradient steps per player update; minibatches of 10,000 |
| Optimizer | Adam, learning rate 0.001; gradient norm clipped to 1 |
| Replay | Independent uniform reservoirs: 40 million records for each player's advantage memory and 40 million for strategy memory |
| Weighting | Linear iteration weights for both advantage and average-policy fitting |
| Regret matching | Normalize positive legal regrets; if none is positive, choose the legal action with highest raw predicted regret |
| Average policy | A separate, freshly initialized strategy network fitted independently at each recorded checkpoint |
| Execution default | CPU, eight PyTorch threads |

One outer iteration completes player 0's traversals and advantage fit, followed
by player 1's traversals and advantage fit. The 4,000-step budget therefore
applies twice per outer iteration. The final strategy network is the learned
average policy used for exploitability and head-to-head comparisons.

The other established comparison seeds are 2025, 31415, 27182 and 16180. The
default is a single-seed diagnostic; it does not support claims about variation
across seeds. No hyperparameters are selected from the resulting trajectory.

[Experiment 34](../deep_cfr_paper_fhp_36h_additional_seeds/README.md) runs all
five seeds afresh for 36 active hours each, using the original committed trainer
and seed-1234 dependency lock. Each seed uses its own concurrent `n2-standard-4`
VM (4 vCPUs, 16 GB RAM, four threads) in Praxis / `us-central1`. The historical
seed 1234 is not pooled into that new cohort.

## Fidelity, adaptations and unresolved publication details

The experiment uses the dedicated `deep_cfr_poker.paper_fhp` implementation so
that restoring the published topology and training choices does not silently
alter the historical baselines. The following decisions are explicit:

1. **Network width and parameter count.** The implementation follows the
   appendix constructor's default width of 256. The main paper's stated 98,948
   parameters cannot be reconciled simply with that width and topology. We
   record the actual Leduc network's **634,115 parameters** and do not claim to
   reproduce the main paper's parameter count.
2. **Leduc card adapter.** The two card groups contain one private card and one
   public card, replacing FHP's two private cards and three-card flop. Physical
   Leduc card `c` is mapped to `4 * (c // 2) + c % 2` in the printed 52-card
   embedding vocabulary. This preserves three ranks and two distinguishable
   copies per rank. An undealt public card is masked with `-1`. No opponent's
   private card is included.
3. **Betting adapter.** Each of Leduc's two rounds has six action slots. Each
   slot stores newly committed chips in one-chip ante units; a check is zero
   and an unused slot is `-1`. A separate presence indicator distinguishes a
   check from an unused slot, as in the printed network. Fixed antes are
   omitted. These game-specific choices replace FHP's betting inputs.
4. **Feature normalization.** The appendix calls a normalization function
   without defining it. This implementation subtracts each row's mean and
   divides by the square root of its population variance plus `1e-5`, without
   learned affine parameters. This is a documented local choice.
5. **Average-policy fitting budget.** The publication does not fully specify
   the final strategy-network fitting budget. We use 4,000 Adam updates with
   batch size 10,000 and the same learning rate and clipping as advantage
   fitting. It is an assumption, not a recovered author specification.
6. **Loss, minibatches and ties.** The loss is the minibatch mean of legal-action
   squared-error sums weighted by `2 * sample_iteration / current_iteration`.
   Strategy outputs use a legal-action softmax. Minibatches sample the retained
   reservoir uniformly with replacement, including when fewer than 10,000
   records are available. Tied maximum raw regrets select the first legal
   action. These numerical and tie-breaking conventions are recorded rather
   than presented as a bit-for-bit reproduction of an unavailable trainer.

Replay records store an information-state identifier, iteration and target
vector. A complete, lossless table reconstructs each observable network input.
This reduces memory use without merging information states, compressing target
values, changing reservoir sampling or imposing a smaller memory capacity.
The encoded input and legal actions are checked across the game's decision
states. The output metadata records configuration, software versions, source
hashes and repository revision.

## Clock and checkpoint protocol

**Active time means traversal plus advantage-network fitting.** Average-policy
fitting, exact evaluation, saving and remote uploads have separate clocks.
`total_training_seconds` adds all average-policy fitting to active time; use
this measure when the comparison includes policy extraction costs. Neither
active time nor that training total is the complete billed VM runtime.

The runner stops at the first completed outer iteration at or beyond 36 active
hours. It never interrupts a player's update halfway through to meet a nominal
time. The actual endpoint may therefore exceed 36 hours, particularly with
this large fitting budget.

Policies are recorded after the first iteration, at half-hour active-time
boundaries, and at node milestones of 100,000; 250,000; 500,000; 1 million;
2 million; 5 million; 10 million; and 15 million. The final endpoint is always
recorded. Nodes count recursive training traversal visits, including chance
and terminal states; evaluation adds no training nodes.

Each checkpoint is the **first completed iteration crossing a boundary**, not
an interpolated policy at the requested time or node count. If an iteration
crosses multiple boundaries, one policy is fitted and evaluated, and its row
lists all boundaries crossed. Plot the actual `training_hours` and
`nodes_touched` coordinates. The 12-, 24- and 36-hour endpoints and the
15-million-node crossing are flagged for comparisons with earlier studies.

Each checkpoint fits a fresh average-policy network from the retained strategy
reservoir. Its deterministic extraction seed is separate from the learner's
random state; extracting and evaluating policies does not alter the subsequent
training trajectory. This enables learning curves while preserving the
training process that would otherwise fit a strategy only at the endpoint.

Full learner state is saved initially, every two active hours at a completed
iteration, and at every final or controlled pilot stop. `checkpoints/latest.pt`
is replaced atomically. The final canonical checkpoint and `end_36h.pt` retain
the completed 36-hour state when later training replaces `latest.pt`.

These full checkpoints include both advantage networks and optimizers, all
three reservoirs and their stream counters, iteration and node counters,
training clocks, random states and the checkpoint schedule. Lightweight policy
snapshots alone are not sufficient to resume training. A crash during a large
outer iteration can lose work since the previous saved iteration boundary.

## Local commands

Run from the repository root with the installed project environment:

```bash
# Tiny end-to-end validation; reduced costs, explicitly labelled as smoke data.
python -m experiments.leduc_poker.deep_cfr_paper_fhp_36h.run train \
  --output-dir outputs/exp31_smoke_seed_1234 --seed 1234 --smoke

# Initial production experiment.
python -m experiments.leduc_poker.deep_cfr_paper_fhp_36h.run train \
  --output-dir outputs/exp31_seed_1234 --seed 1234 \
  --training-hours 36 --device cpu --torch-num-threads 8

# Optional full-configuration timing pilot, in a separate directory.
python -m experiments.leduc_poker.deep_cfr_paper_fhp_36h.run train \
  --output-dir outputs/exp31_pilot_seed_1234 --seed 1234 \
  --training-hours 36 --max-iterations 1 --device cpu --torch-num-threads 8

# Later continuation of the same learner to 72 cumulative active hours.
python -m experiments.leduc_poker.deep_cfr_paper_fhp_36h.run train \
  --output-dir outputs/exp31_seed_1234 --seed 1234 \
  --training-hours 72 --device cpu --torch-num-threads 8 --resume
```

`--training-hours` and `--max-iterations` are cumulative targets on resume,
not additional budgets. Seed, learning configuration and recording schedule
must match the saved checkpoint. Resume validation also checks the learner and
configuration source hashes, PyTorch/NumPy/OpenSpiel versions and device type.
Exact numerical continuation still depends on compatible runtime and hardware;
an identical device label does not guarantee identical CPU/GPU hardware or
floating-point behavior. A timing pilot reports
`iteration_limit_reached`, not successful completion of the 36-hour study.
Use `--resume --training-hours 36` to continue an interrupted initial run.

`--run-dir` is an alias for `--output-dir`. If neither is provided, `--output-root`
creates a timestamped run directory. `--seeds` accepts exactly one seed here;
run additional seeds in separate processes to preserve independent clocks.
`--verbose` enables diagnostic logging.

## Results and cross-experiment comparisons

Exact OpenSpiel evaluation reports `nash_conv`,
`exploitability = nash_conv / 2`, and `average_policy_value` (player 0's
self-play value). All are in **native Leduc payoff units**, not FHP millibig
blinds per game. Do not compare these numbers to papers using total
exploitability, another game or a different payoff normalization without an
explicit conversion.

| Output | Purpose |
| --- | --- |
| `experiment_metadata.json`, `experiment.log` | Configuration, provenance, status and progress |
| `analysis/checkpoint_metrics.csv` and `.json` | Exact metrics, actual time/node coordinates, crossed milestones, policy fitting costs, artifact paths and SHA-256 hashes |
| `checkpoint_curves.csv` | Same checkpoint rows under the repository's usual curve filename |
| `multiseed_curves.npz` | Pickle-free numeric arrays for the single seed in this run |
| `analysis/iteration_metrics.csv` | Traversal/fitting durations, replay sizes, losses and gradient diagnostics per iteration |
| `analysis/training_summary.json`, `seed_summary.csv` | Final status, endpoint performance, timing totals and resume information |
| `snapshots/seed_<seed>_iter_<iteration>_snapshot.pt` | Lightweight average-policy weights compatible with the repository's `LoadedPolicy` |
| `policy_tables/seed_<seed>_iter_<iteration>.json` | Complete, portable information-state action probabilities for exact comparisons |
| `checkpoints/latest.pt`, `latest.json` | Most recent complete resumable learner and its coordinate manifest |
| `checkpoints/seed_<seed>_iter_<iteration>_full.pt`, `end_36h.pt` | Retained final learner state and initial-budget alias |

The `compare` command calculates exact expected value against a saved opponent
in both seat assignments and reports the seat-averaged result. Repeat
`--opponent` to compare several earlier models:

```bash
python -m experiments.leduc_poker.deep_cfr_paper_fhp_36h.run compare \
  --candidate outputs/exp31_seed_1234/policy_tables/seed_1234_iter_ITERATION.json \
  --opponent PATH_TO_EARLIER_COMPATIBLE_SNAPSHOT.pt \
  --opponent PATH_TO_ANOTHER_POLICY_TABLE.json \
  --output outputs/exp31_seed_1234/analysis/head_to_head.json
```

Replace the example paths and iteration with the actual saved artifacts.
Opponents may be the exported policy-table format or snapshots supported by
`LoadedPolicy`; an arbitrary checkpoint from another repository is not
automatically compatible. Other algorithms can be compared after exporting
their policies into the same information-state table format. Use matching
seeds and actual training/node coordinates where available, and report any
differences in tuning effort, compute, clocks or checkpoint selection.

## Cloud job generation and resuming

`gcp/deep_cfr_paper_fhp_36h_batch.py` writes a Batch JSON specification; it never
submits a job. A full, committed and pushed 40-character Git SHA is required.
The default is **one standard-provisioned `n2-highmem-8` VM for seed 1234**:
eight vCPUs, 64 GB memory and a 200 GB balanced persistent boot disk.
The extra memory accommodates large replay reservoirs, network minibatches
and checkpoint serialization. It is a starting resource allocation, not a
measured runtime prediction.

```bash
python gcp/deep_cfr_paper_fhp_36h_batch.py \
  --output /tmp/exp31_train.json \
  --repo-ref FULL_PUSHED_COMMIT_SHA \
  --run-id exp31-paper-fhp-36h \
  --bucket-root gs://YOUR_BUCKET/experiments \
  --service-account YOUR_BATCH_SERVICE_ACCOUNT \
  --seeds 1234
```

The task's default 96-hour wall-time limit includes installation, all policy
fitting, exact evaluation and uploads; it does not change the 36-hour active
training target. Adjust `--max-wall-hours` after the timing pilot if necessary.
Additional comma-separated seeds create one independent task per seed;
`--parallelism` can limit concurrent VMs. `--kind smoke` uses the tiny smoke
configuration and a tiny time budget. `--max-iterations 1` makes a production
configuration timing pilot; give it a separate run ID.

Outputs are uploaded to `<bucket-root>/<run-id>/seed_<seed>/`. A new run first
claims that prefix atomically so a repeated run ID cannot silently overwrite
the existing experiment. The runner uploads synchronously after complete
checkpoint generations; the batch wrapper uploads once more on exit.
Temporary files are excluded, and failed uploads cause a nonzero job result.
Before training, the wrapper records `environment_requirements.txt` with the
resolved package versions, excluding the editable repository path. This file
is included in the first checkpoint upload. Fresh runs resolve the repository's
dependency constraints; the resulting version lock is part of that run's
provenance.

To resume on another VM, generate a new job with the same run ID, bucket,
seed and source commit, adding `--resume --training-hours 72` (and adequate
`--max-wall-hours`). Before installing experiment dependencies, the task
downloads that seed's saved outputs and requires both `checkpoints/latest.pt`
and `environment_requirements.txt`. It installs those recorded dependency
versions, then installs the separately pinned repository without re-resolving
dependencies. Missing locks fail explicitly rather than starting with newly
resolved package versions. Automatic task retries are disabled; continuation
is explicit. Completed endpoint checkpoints remain available.

The job requires a Batch image with `gcloud`, outbound package/repository
access, and a service account able to read and write the selected bucket.
Neither this README nor generating its JSON starts chargeable computation.
