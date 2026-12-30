# Experimental full-ring N-methyl scans

The default enumeration and ranking modes remain `legacy`. Opt in for simple
head-to-tail rings with standard L/D amino acids and optional existing backbone
N-methyl groups. The peptide dependencies include RDKit and NumPy. No model
weights or measurement tables are bundled. Validation so far is retrospective,
single-objective PAMPA only.

## Use through Python or MCP

~~~python
from peppilot.design.generators import MonomerOptimizationEngine

engine = MonomerOptimizationEngine()
parent = "cyclo(dA-dL-dL-P-L-F)"
pool = engine.enumerate_medicinal_modifications(
    parent, scan_mode="cyclic_nme", fixed_positions=[6]
)
assert {c["site_index"] for c in pool["candidates"]} == {1, 2, 3, 5}

# A parent by itself cannot establish a structure–property relationship.
reply = engine.propose_surrogate_pareto_batch(
    parent_notation=parent,
    history_records=[{"notation": parent, "metrics": {"PAMPA": -5.43}}],
    objectives=[{"metric": "PAMPA", "direction": "maximize"}],
    feature_mode="cyclic_pairs_nme", fixed_positions=[6],
)
assert reply["status"] == "insufficient_history"
assert not reply["proposed_candidates"]
~~~

Pass the same arguments to MCP tools `peppilot_enumerate_modifications` and
`peppilot_propose_pareto_batch`, using `parent_notation` for the first positional
argument. Both new feature modes select the same full-ring scan automatically.

| Option | Behavior |
| --- | --- |
| `scan_mode="cyclic_nme"` | Single backbone N-methyl scan only. Overrides other strategy switches and requires an enabled N-methyl scan. |
| `feature_mode="cyclic_pairs_nme"` | Directed adjacent residue counts over the full cycle, including D/L and methylation state. |
| `feature_mode="morgan3_nme"` | Sparse chiral Morgan counts from the verified graph, radius 3. |

The opt-in scan preserves the head-to-tail bond and excludes proline,
D-proline, existing N-methyl sites and explicitly fixed positions. It rejects
nonstandard monomers and any additional link. Site numbers are 1-based in
the supplied notation. Remap fixed positions when rotating an input.
`site_index` is the first available representative. `equivalent_sites`
lists every allowed position yielding the same product. An unlocked site
may produce a graph equivalent to an edit at a symmetry-related fixed site.
Graph identity and truncation order use canonical isomeric SMILES. Chemical
hashes and BILN text can differ across rotations. The opt-in scan adjusts
the ancillary protease heuristic to use circular neighbors.

## Interpret the result before selecting a site

Use measurements with comparable endpoint, units and assay conditions.
The client checks comparability. QC failures and rows without requested
endpoints are excluded. Supply numeric bounds with a per-endpoint
`censoring` or `censored` map containing `left` or `right`. Repeats remain
training rows but count once per graph in the support check. Candidates
measured for any active endpoint are excluded by graph from the batch.

| Status | Interpretation |
| --- | --- |
| `empty_pool` | No eligible unobserved graph remains. |
| `no_observations` | No usable measurements for any requested objective. |
| `insufficient_history` | At least one objective has no usable data, a single graph, constant observations, identical historical features or only censored data. See `objective_support`. |
| `all_tied` | All remaining scores tie within 1e-9. |
| `flat_posterior_mean` | All objectives predict the same means across sites within 1e-9. Differences in uncertainty alone cannot nominate a winner. |
| `ok` | Check `warnings`, `top_tie_sites` and `batch_splits_tie` before using the batch. |

For a non-ok status the proposal list is empty. Remaining candidates are in
`unranked_candidates`. For partial ties, `score_group` identifies equal scores
before truncation. `feature_collisions` flags distinct graphs mapped to the
same input. A transfer warning appears if no nonparent observation has the
same cyclic base sequence within two D/L changes, ignoring N-methyl marks.
This descriptive threshold comes from a stress test and carries no calibrated
success probability. The warning does not change the scores.

Each descriptor is L2-normalized and shares a coordinate system across
usable observations and products. The scalar GP keeps its RBF length scale,
diagonal noise, censoring policy and weighted EI plus 0.25 times signed mean.
NumPy computes the Gram matrix and Cholesky factor in the two new modes.
The default solver stays pure Python. Ranking uses unrounded acquisition.
Predicted scores do not establish experimental benefit over the parent.

For the new modes, the agent tool trace records `ranking_status`,
`feature_mode`, `top_tie_count` and `ranking_warnings`. A successful tool call
can return an empty proposal list. The agent instructions describe how to opt
in. A language model can still choose a different tool or omit the option.
If you need reproducible routing, pass the mode explicitly through Python or MCP.

Use a single HELM peptide block with one matching closure. Supplying conflicting
measurements in `metrics` and `objectives`, or different molecular graphs in
`notation` and `sequence`, raises an error. These guards apply to the new
modes only. Ring descriptors can collide on other data. Inspect the collision
report even when scores appear to differ.

Two CycPeptMPDB aliases, `[Me_dL]` and `[Me_dA]`, compile as `[medL]`
and `[medA]`. The local database counts them as both D and N-methylated
while preserving the source HELM. The case-sensitive token `meT` means
N-methylated threonine. These compatibility fixes also apply outside the
new ranking modes. Other unrecognized monomers remain unsupported.

When a standalone agent run calls only the new ranking modes for one
parent, no call produces an eligible ranking and the last call explicitly
abstains, the final answer reports the abstention and the result includes
`ranking_abstention`. This guard covers a model misreading an unranked list.
It does not validate the model's tool choice, invented inputs, mixed-tool
reasoning, partial ties or interpretation of successful predictions.
