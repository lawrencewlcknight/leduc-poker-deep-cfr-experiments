# Experiment 40. Selected and paper-derived Deep CFR in Leduc

Does the selected Deep CFR benchmark earn a positive expected return
against the paper-derived benchmark? Both play standard two-player
OpenSpiel Leduc poker with their fitted average policies.

| Side | Source run | Checkpoint | Mean exact exploitability |
|---|---|---|---:|
| A, selected | `exp37-selected60h-20261227-225651` | 48 solver hours | 0.05153 |
| B, paper-derived | `exp38-paper-fhp120h-20261229-185324` | 120 active hours | 0.06830 |

The selected benchmark follows the thesis checkpoint choice. Its solver
clock includes policy fitting and diagnostics. The paper-derived clock
counts traversal and advantage fitting. This comparison measures direct
playing strength at those checkpoints. The two methods have different
training budgets.

## Policies

For each seed use the first freshly fitted average policy at or beyond the
threshold in `checkpoint_curves.csv`. For A this requires
`iterations_since_policy_train == 0`. Check each choice against the
corresponding milestone in `analysis/continuation_summary.json`. Four
paper-derived runs continued past their 120-hour milestone.

| Seed | Selected iteration | Paper-derived iteration |
|---:|---:|---:|
| 1234 | 12,700 | 226 |
| 2025 | 12,250 | 227 |
| 31415 | 12,250 | 222 |
| 27182 | 11,900 | 215 |
| 16180 | 13,150 | 225 |

[`sources.json`](sources.json) pins each Cloud Storage generation, byte
count, SHA-256, seed, iteration, hours, node count and exploitability.
The evaluator checks the bytes before loading each input. It converts A's
network snapshots to tables and reads B's original tables directly.
Both pass the same checks for information states, legal actions and
probabilities. Each policy must reproduce its recorded exact
exploitability (NashConv/2) within 0.000001 antes per hand.

## Run locally

From the Leduc Deep CFR repository root, use the project Python environment
and a gcloud account with read access to the training outputs.

```bash
python3 -m experiments.leduc_poker.deep_cfr_selected_vs_paper.run --fetch
```

The ten inputs occupy less than 1 MB. The command caches them under
`outputs/exp40-inputs/`. Omit `--fetch` to run offline after the first
download. The evaluator uses one CPU thread and requires no training or
Batch submission. Each run gets a new directory under `outputs/`. Use
`--run-dir` for a specific empty destination, or `--seeds 1234,2025`
for a smaller check. A subset has `full_comparison` set to false.

## Interpretation and outputs

OpenSpiel evaluates the full game tree for every pairing. For each
pair we average A's expected payoff as player 0 and as player 1.
A positive return favours the selected policy. The primary estimate gives
equal weight to all 25 pairings. The five same-seed pairings provide a
secondary check.

Each policy appears in five matchups. To describe seed variation we
enumerate all 3,125 ordered bootstrap draws of five seed labels with
replacement, applying each draw to both axes of the return matrix.
The reported standard error is the standard deviation of these means.
The 95% percentile interval is descriptive given the five training seeds.
A positive pairing counts one favourable expected return, regardless of
the number of hands a player might win in a sampled match.

- `aggregate_summary.json` gives the mean in antes per hand, counts, matched-seed mean and bootstrap statistics.
- `analysis/head_to_head.csv` gives both seat values from A's perspective and their mean.
- `analysis/head_to_head.png` shows the return matrix with row and column means.
- `analysis/policy_checks.csv` and `analysis/sources.json` record the verification results and input identities.
- `policy_tables/` contains A's converted tables. B's original tables are in the input cache.
- `experiment_metadata.json` and `experiment.log` record the environment and run details.

## Reproduce the archived comparison

The full run `exp40-deep-cfr-h2h_20261231_120730` used Python 3.12.2, OpenSpiel 1.5,
PyTorch 2.7.0 and NumPy 1.26.4. A earned +0.00289415 antes per hand
(bootstrap SE 0.00104607) and had a positive return in 21 of the 25
pairings. The mean over the five same-seed pairings was +0.00269725.

The results are archived at
`gs://praxis-citron-391817-leduc-poker-results/exp40-deep-cfr-h2h_20261231_120730/`.
For another run, supply a fresh output directory and check the regional
bucket before copying results.

```bash
(
  set -eu
  RUN="exp40-deep-cfr-h2h_$(date -u +%Y%m%d_%H%M%S)"
  BUCKET="gs://praxis-citron-391817-leduc-poker-results"
  python3 -m experiments.leduc_poker.deep_cfr_selected_vs_paper.run --fetch --run-dir "outputs/$RUN"
  LOCATION=$(gcloud storage buckets describe "$BUCKET" --format='value(location,location_type)')
  [[ "$LOCATION" == $'EUROPE-WEST1\tregion' ]] || exit 1
  gcloud storage rsync --recursive --no-clobber "outputs/$RUN" "$BUCKET/$RUN"
)
```

Run the offline checks with
`python3 -m unittest tests.test_deep_cfr_selected_vs_paper`.
