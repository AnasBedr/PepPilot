# Single-residue edits for linear peptides and head-to-tail rings

Use enumeration to list verified products. Use ranking to select a batch for
follow-up when you have comparable measurements. Both operations are opt-in.
Install the peptide dependencies from a checkout with
`python -m pip install '.[peptide]'`. No training measurements are bundled.

## Try it in Python

This example limits a ring scan to two replacement residues, locks sites 2
and 3, and keeps two distinct products. It then checks what happens if you
request a ranking without measurements.

~~~python
from peppilot.design.generators import MonomerOptimizationEngine

engine = MonomerOptimizationEngine()
options = dict(
    parent_notation="cyclo(F-L-G-A-L-F)",
    edit_types=["canonical"],
    canonical_subset="AF",
    fixed_positions=[2, 3],
    max_candidates=2,
)
pool = engine.enumerate_medicinal_modifications(scan_mode="single_edit", **options)
assert pool["candidate_count"] == 2 and pool["truncated"]
for c in pool["candidates"]:
    print(c["edit"], c["equivalent_sites"], c["canonical_biln"])

result = engine.propose_surrogate_pareto_batch(
    **options,
    feature_mode="morgan3",
    objectives=[{"metric": "test_score", "direction": "maximize"}],
    history_records=[],
)
assert result["status"] == "no_observations"
assert result["proposed_candidates"] == []
~~~

For a real run, use the endpoint name in your data and pass the measured
rows as `history_records`. Both new feature modes generate the single-edit
pool automatically. Supply `scan_mode` only for enumeration.

## CLI

To repeat the ring scan, pass space-separated lists for edit types and fixed
positions. Noncanonical targets also take a space-separated list.

~~~bash
peppilot optimize 'cyclo(F-L-G-A-L-F)' --scan-mode single_edit \
  --edit-types canonical --canonical-subset AF \
  --fixed-positions 2 3 --max-candidates 2
~~~

For a ranking request, save the following test input as `history.json`.

~~~json
{
  "history_records": [],
  "objectives": [{"metric": "test_score", "direction": "maximize"}]
}
~~~

Passing `--history-json` switches the CLI to ranking. This example keeps the
third residue of a capped linear peptide fixed. The empty history produces
three unranked candidates.

~~~bash
peppilot optimize 'ac-A-G-L-F-nh2' --history-json history.json \
  --feature-mode residue_pairs --edit-types d_inversion nnaa \
  --nnaa-subset Nle Aib --fixed-positions 3 --max-candidates 3
~~~

A history file can contain the complete MCP ranking request shown below.
The positional notation takes precedence over the file's `parent_notation`.
Explicit CLI flags override `feature_mode`, edit filters, `fixed_positions`,
`max_candidates`, `batch_size` and `pH`. Omitted flags preserve the file values.
The CLI also accepts `history` as an alias for `history_records`. If both
fields appear, their values must agree.

Use the exact top-level keys for the chosen operation. The CLI, MCP server and
script reject unknown keys so a misspelled filter cannot expand the search.

## MCP and bundled Pareto skill

Call `peppilot_enumerate_modifications` with these arguments.

~~~json
{
  "parent_notation": "cyclo(F-L-G-A-L-F)",
  "scan_mode": "single_edit",
  "edit_types": ["canonical"],
  "canonical_subset": "AF",
  "fixed_positions": [2, 3],
  "max_candidates": 2
}
~~~

Call `peppilot_propose_pareto_batch` with the following arguments to reproduce
the linear peptide example.

~~~json
{
  "parent_notation": "ac-A-G-L-F-nh2",
  "feature_mode": "residue_pairs",
  "edit_types": ["d_inversion", "nnaa"],
  "nnaa_subset": ["Nle", "Aib"],
  "fixed_positions": [3],
  "max_candidates": 3,
  "objectives": [{"metric": "test_score", "direction": "maximize"}],
  "history_records": []
}
~~~

The [bundled skill](../../skills/native/pareto-lead-optimization/SKILL.md)
accepts either JSON object as `request.json` or on stdin. It ranks only if
`objectives` is nonempty. Run from the repository root.

~~~bash
python skills/native/pareto-lead-optimization/scripts/run.py --describe
python skills/native/pareto-lead-optimization/scripts/run.py --input request.json
~~~

## Define the candidate pool

Use a single chain of at least two residues in supported BILN or single-chain
HELM notation. A ring must have only the N-to-C backbone closure. Additional
links, bicyclic structures and multiple components are unsupported. The
compiler verifies isomeric graphs with RDKit and preserves topology and caps.

Omit `edit_types` to enable all four families, or supply a nonempty list of
distinct names. Each product has one change. Filters apply to targets and
require their corresponding family.

| Edit type | Eligible changes |
| --- | --- |
| `canonical` | Replace a standard residue with another standard amino acid. Defaults to all 20 targets. Use a string of distinct uppercase codes such as `canonical_subset="AF"` to narrow the list. Preserve N-methylation and D configuration where applicable. Glycine is achiral and N-methylproline is excluded. |
| `d_inversion` | Convert a standard L residue to D, retaining any backbone N-methyl mark. Glycine and existing D residues are skipped. |
| `n_methyl` | Add one backbone N-methyl group. Skip a free linear N terminus, proline, peptoids and already methylated sites. |
| `nnaa` | Default substitutions are M → Nle, F → Cha, W → Nal, A/G/S → Aib and K → Orn. An explicit `nnaa_subset` replaces these rules with a list of distinct registered noncanonical targets. D and N-methylated source residues are excluded. |

Positions are **one-based in the supplied notation**, excluding caps. If you
rotate a ring, remap `fixed_positions` with the sequence. Both closure ends
are editable unless fixed. The compiler treats `Sar` and `meG` as the same
residue for identity and descriptor purposes. Symmetry-equivalent edits
share a product. Its `site_index` is the smallest eligible input position
and `equivalent_sites` lists all eligible positions producing that graph.

The generator cycles through edit families and alternates sites within
each family. It verifies all products and counts distinct graphs before
reporting `total_unique_candidates`. The cap limits the retained pool and
does not reduce the number of graphs constructed. Check `truncated` before
claiming exhaustive coverage. Enumeration order has no ranking meaning.

* `max_candidates` defaults to 120 for single-edit enumeration and 240 for
  single-edit ranking. The cap applies before removing observed products.
  Set the same explicit limit and filters to compare pools. Increase the
  limit if observed products consume all available slots.
* `batch_size` limits the returned proposals. Its default is 8 in Python,
  the CLI and MCP, and 6 in the skill script. Supply positive integers for
  both limits.

## Compare descriptors on the same pool

Hold the parent, pH, positions, filters, candidate limit, training rows,
objectives and batch size fixed. Change only `feature_mode`.

| Ranking mode | Gaussian process inputs |
| --- | --- |
| `residue_pairs` | L2-normalized counts of ordered neighboring residue tokens, including stereochemistry and modifications. Rings include the last-to-first pair. Linear chains include terminal markers for the caps. |
| `morgan3` | L2-normalized sparse Morgan counts from the verified molecular graph, using radius 3 and chirality. |
| `legacy` with explicit `edit_types` | The same single-edit pool and ranking checks with the six original features. These encode charge, mean hydropathy, permeability and stability indices, scaled polar surface area and cLogP. Ring scoring includes the closure. |

With no mode or edit filters, the previous `legacy` behavior remains in
effect. The [dedicated backbone N-methylation scan](cyclic-nme.md) still
uses `scan_mode="cyclic_nme"` and ranking modes `cyclic_pairs_nme` or
`morgan3_nme` for standard head-to-tail rings. Keep the new edit filters
out of that workflow.

## Supply history and interpret the result

Use matching assay protocols, units, endpoint directions and measurement
scales. Keep linear and cyclic histories separate. Each objective needs a
unique `metric`, a `direction` of `maximize` or `minimize` (default
`maximize`), and an optional positive `weight` (default 1).

In Python, construct one row per observation. Here `measured_value` is the
actual measurement read from the assay table and `endpoint` matches the
objective's `metric`.

~~~python
def history_row(notation, endpoint, measured_value, flag="exact"):
    return {
        "notation": notation,
        "metrics": {endpoint: measured_value},
        "censoring": {endpoint: flag},
    }
~~~

Each history row supplies `notation` and a `metrics` mapping from endpoint
name to finite numeric value. For a censored observation, record its numeric
bound and set the corresponding `censoring` entry to `left` for a value below
the bound or `right` for a value above it. The default is `exact`. Rows
failing `qc_passed` or with a `qc_status` other than `valid` are skipped.
A graph observed for any requested endpoint is excluded from proposals.
Check `observed_excluded` and each endpoint's `objective_support`.

| Ranking status | Interpretation |
| --- | --- |
| `empty_pool` | No unobserved products remain in the retained pool. Check locks, edit eligibility and truncation. |
| `no_observations` | No usable measurements were supplied for the requested objectives. |
| `insufficient_history` | At least one objective lacks support. Check its `reason` for missing observations, one distinct graph, constant values, identical features or only censored observations. Replicates of the parent alone are insufficient. |
| `all_tied` | All evaluated products tie on acquisition score. |
| `flat_posterior_mean` | Posterior means are flat for every objective. Uncertainty alone cannot establish predicted improvement. |
| `ok` | Inspect `proposed_candidates`, warnings and tie groups before interpreting the batch. |

For any non-`ok` ranking status, `proposed_candidates` is empty. Treat
`unranked_candidates` as alternatives without a preferred order. Invalid
inputs such as unsupported topology or a missing censoring bound raise
errors. Correct those inputs before retrying.

Distinct products can share a descriptor vector. Inspect `feature_collisions`.
A top tie (`top_tie_count` greater than one) has no unique winner.
For a tied lead, `top_tie_edits` lists every leading edit, including
different targets at the same position and entries outside the batch. Use
`score_group`, `score_ties` and `top_tie_sites` to interpret ties even if
`batch_splits_tie` is true. Batch selection also considers site and strategy
diversity. An acquisition score is a model-based selection criterion.

`limited_transfer_support` warns when no measured nonparent matches length
and termini within two residue edits, allowing cyclic rotations. This check
does not validate transfer. Neither feature separation nor an `ok` result
guarantees improved measurements or generalization to new scaffolds,
assays or modification types.

## Compatibility of Hyp records

The compiler now uses the bundled `Hyp` template (2S,4R) for
4-hydroxy-L-proline. Older builds generated its C4 epimer (2S,4S).
Recompile any stored Hyp structures and recompute graph-dependent
results before combining them with new runs. The chemical identity
includes this stereochemical correction for Hyp, so old cached results
cannot be silently reused under the same key.
