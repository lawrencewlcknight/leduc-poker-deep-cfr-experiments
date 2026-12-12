# Experiment 34: four additional seeds for the Leduc Deep CFR reference

Complete Experiment 31's five-seed cohort by training **2025, 31415, 27182 and
16180** independently for **36 cumulative active hours each**. Retain the
completed seed **1234** from `exp31-paper-fhp-20261206-165153`. The new learners
start from scratch: they do not inherit seed 1234's weights or replay memories.
The launcher rejects seed 1234 and creates one concurrent VM per selected seed.

This is a replication extension, with no hyperparameter selection or learner
changes. Experiment 34 identifies the batch; each worker executes the original
Experiment 31 training entry point, so its learner outputs retain experiment
ID 31. `cohort.json` records the relationship. This is Leduc, independently of
the FHP Experiment 12 additional-seed study.

## Original protocol and source

The [Experiment 31 guide](../deep_cfr_paper_fhp_36h/README.md) defines the complete
learner, game adapter, fidelity limitations and recording protocol. Workers
check out the exact original commit:

```text
e14d4e20bade24981d9569a0f685f568b1df878f
```

They execute `experiments.leduc_poker.deep_cfr_paper_fhp_36h.run`, preserving
10,000 traversals/player; fresh width-256 advantage networks and Adam state;
4,000 fitting steps with batch size 10,000; learning rate 0.001; 40-million-row
reservoirs; linear iteration weighting; and independent fresh average-policy
fitting at recorded checkpoints. Exact NashConv/2 exploitability is measured
after the first iteration, at half-hour active-time crossings, at the original
node milestones, and at the endpoint. Full resumable states are saved initially,
every two active hours, and at the endpoint.

**Active time includes traversal and advantage fitting only.** Policy fitting,
evaluation, persistence and upload are outside the 36-hour clock, exactly as in
Experiment 31. Training stops after a complete outer iteration crosses the
target. The original seed used 36.24 active hours plus 10.56 policy-fitting hours;
plan for roughly 47 hours of elapsed training, with variation between seeds and
VMs. Four VMs avoid serial training, but do not imply completion within 36 wall
hours. Each task retains the original 96-hour safety timeout and no retries.

## Dependency and infrastructure fidelity

`reference_environment_requirements.txt` is the byte-for-byte dependency lock
downloaded from the original seed's migrated results on 12 December 2026:

```text
gs://praxis-citron-391817-leduc-poker-results/exp31-paper-fhp-20261206-165153/seed_1234/environment_requirements.txt
SHA256: a3e72f4274f9a2e85bed378b28dc5fb3f30318ea216b60836abe71dda7b873e6
```

The generated job embeds this lock, so launch does not depend on a later edit
to the remote object. Every recorded runtime package is pinned, including
PyTorch `2.15.0+cpu`, OpenSpiel `2.0.2`, NumPy `1.26.4` and SciPy `1.17.1`.
Workers install these pins, run `pip check`, and verify all installed versions,
Python `3.11.2`, the Git revision, and the three recorded trainer/config/learner
source hashes before training. The package installer/build tools are bootstrapped
separately; the original run did not record their versions in its lock.

Each worker uses the original `n2-highmem-8` machine type (8 vCPUs, 64 GB RAM,
200 GB balanced boot disk), eight PyTorch threads, and the original Batch Debian
12 image `batch-debian-12-official-20261130-00-p01`. Jobs use project
**`praxis-citron-391817`**, region **`us-central1`**, and service account
`leduc-experiment-runner@praxis-citron-391817.iam.gserviceaccount.com`. The existing
Praxis results bucket is retained; its storage location is not changed.

Changing region may change CPU hardware and throughput; the recorded runtime
checks do not establish bitwise equivalence between different machines. Report
actual active time, policy-fitting time and training nodes for every seed.

## Prepare and launch

Run from the repository root. The Python command only writes a self-contained
Batch JSON; submission is a separate command. No source upload is required,
because the workers fetch the original, already-pushed Git commit.

```bash
RUN_ID="exp34-paper-fhp-seeds-$(date -u +%Y%m%d-%H%M%S)"
RUN_DIR="outputs/$RUN_ID"

python3 gcp/deep_cfr_paper_fhp_additional_seeds_36h_batch.py \
  --run-id "$RUN_ID" --output "$RUN_DIR/train.json"

gcloud batch jobs submit "$RUN_ID" \
  --project praxis-citron-391817 --location us-central1 \
  --config "$RUN_DIR/train.json"

gcloud batch jobs describe "$RUN_ID" \
  --project praxis-citron-391817 --location us-central1 \
  --format='json(status.state,status.taskGroups.group0.counts)'
```

The equivalent local preparation entry point is
`python3 -m experiments.leduc_poker.deep_cfr_paper_fhp_36h_additional_seeds.run`.
This cohort entry point generates a job; the unchanged Experiment 31 worker CLI
retains the standard training output-directory, seed and logging interfaces.
Defaults select all four missing seeds with parallelism four and one task per
node. A run ID must begin with `exp34-`. Each fresh seed output is claimed
atomically before training, so an existing seed directory cannot be overwritten.

For an optional cloud smoke, use a distinct `exp34-smoke-...` run ID and
`--kind smoke`. This uses only seed 2025 by default, reduced training settings,
and a two-hour wall limit. Smoke output is not production evidence.

To resume interrupted extension seeds, retain the original extension `RUN_ID`,
generate another JSON with `--resume --seeds 31415,16180` (or the failed subset),
and submit it under a new Batch job name. The output run ID stays unchanged.
The launcher verifies the saved run/seed claim and requires `checkpoints/latest.pt`.
The original trainer restores full learner/replay/RNG state and targets 36
cumulative hours; it does not add another 36 hours. Wait for the previous job
to terminate before starting recovery for the same seeds.

## Outputs and five-seed analysis

New output prefixes are:

```text
gs://praxis-citron-391817-leduc-poker-results/<RUN_ID>/seed_2025/
gs://praxis-citron-391817-leduc-poker-results/<RUN_ID>/seed_31415/
gs://praxis-citron-391817-leduc-poker-results/<RUN_ID>/seed_27182/
gs://praxis-citron-391817-leduc-poker-results/<RUN_ID>/seed_16180/
```

Each retains Experiment 31's `experiment_metadata.json`, `experiment.log`,
`seed_summary.csv`, `checkpoint_curves.csv`, `multiseed_curves.npz`, analysis
metrics, policy tables, snapshots and full checkpoints. Additional provenance:
`cohort.json`, `cloud_run_claim.json`, `reference_environment_requirements.txt`,
`reference_verification.json`, and the worker's `environment_requirements.txt`.

Combine only completed production outputs with the original seed 1234 to form
`(1234, 2025, 31415, 27182, 16180)`. Report final exploitability as a five-seed
mean and standard error (sample SD / sqrt(5)), alongside per-seed results and
actual budgets. Use the original first-crossing 12/24/36-hour and node-milestone
rows; do not treat multiple checkpoints as independent training replications.
Keep endpoint and best-observed results distinct. No results have yet been
generated for this extension.

## Validation

```bash
python3 -m pytest tests/test_paper_fhp_additional_seeds.py \
  tests/test_paper_fhp_batch.py tests/test_paper_fhp_experiment.py -q
```

Tests check four-way task/VM mapping, exclusion of seed 1234, source and dependency
pins, failure on runtime drift, generated-shell validity, recovery, and four
independent reduced runs executed from the original Git archive. Local smokes
use the locally installed runtime and test execution/output behavior; production
workers must pass the stricter original-environment checks. No test submits a
cloud job or spends the 36-hour training budget.
