<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot" width="112" />

# PepPilot

**Computational design and structural analysis of macrocyclic, lariat and crosslinked bicyclic peptides**

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)

[中文](README_zh.md) · [Quickstart](#quickstart) · [Research examples](#research-examples) · [Benchmark](#benchmark) · [Cite PepPilot](CITATION.cff)

</div>

Which residues form the ring of a lariat peptide and which make up its tail? How can you compare bicyclic analogues without changing the crosslink sites? PepPilot lets you specify these connections, inspect the resulting structures and compare the molecular properties of different variants.

You can run the open-source tools directly from the command line or connect a language model to use PepPilot as a research agent. The agent can review structural checks and propose the next batch of candidates. The quickstart requires no model or API key.

## Quickstart

Use Python 3.11 or later in a fresh virtual environment. Run the following commands in your terminal.

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
python -m pip install ".[peptide]"
python examples/quickstart_pipeline.py
```

The [example](examples/quickstart_pipeline.py) walks through three questions you might ask when reviewing a design.

| Question | What to look for in the output |
| --- | --- |
| Which residues connect to the crosslinker? | `locked_anchors` lists positions 2, 5 and 8 in the TBMB-linked bicycle. |
| Which variants would you review next? | The example uses **simulated** assay data, including upper and lower bounds, to rank variants and suggest three candidates. |
| Does the file contain a usable 3D conformer? | The embedded structure returns `conformer_geometry_passed: true`. The control lacks 3D coordinates and returns `missing_3d_coordinates`. |

The geometry check covers the example's structural criteria. Binding affinity, permeability and biological activity still require experimental evidence.

## Research examples

### Check ring closure and stereochemistry

```bash
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --developability
```

Here `dF` denotes D-phenylalanine. The N-terminal chloroacetyl group forms a thioether with Cys7, leaving `T-W-D-S` outside the ring. Compare `canonical_biln` and `canonical_helm` to check how the same linkage is represented in BILN and HELM v2. The output also includes charge and molecular descriptors for comparing analogues.

PepPilot supports head-to-tail, disulfide, lactam and thioether rings, as well as TBMB, TATA and DBMB crosslinks. For noncanonical residues and backbone N-methylation, check the [supported notation](src/peppilot/chemistry/notation.py). Some entries in the [monomer catalogue](src/peppilot/assets/pypept_monomers.csv) are available for lookup only.

### Compare analogues on a fixed scaffold

```bash
peppilot optimize "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --max-candidates 12
```

This enumerates substitutions while preserving the three attachment sites. Inspect `locked_positions` before comparing candidates. If you have assay data, the [worked example](examples/quickstart_pipeline.py) shows how to represent upper and lower bounds when ranking a new batch.

### Review experimental context

- Run `peppilot synthesis` with a peptide notation to review potential synthesis difficulties and related literature. Check the original reports for the conditions used.
- Run `peppilot dbs` to see the database catalogue and local availability. The query interface supports ChEMBL online and local copies of CycPeptMPDB (`PEPPILOT_CYCPEPTMPDB_CSV`) and DBAASP (`PEPPILOT_DBAASP_DIR`).
- Compare measurements within the same assay and units. For example, keep PAMPA and Caco-2 permeability measurements separate. An unmounted database provides no evidence about whether a peptide has been measured.

### Review a proposed binding pose

Given a receptor structure and a set of reference contacts, the [pocket analysis tool](skills/native/pocket-macrocycle-docking/SKILL.md) reports recovered contacts, missing contacts and steric clashes. These diagnostics can guide the next design round. A pose that recovers more contacts can still receive a lower score if it introduces clashes.

<p align="center">
  <img src="docs/assets/peppilot_architecture_en.svg" alt="How PepPilot connects peptide representation, structural calculations and feedback during design" width="100%" />
</p>

PepPilot can check chemical connectivity and stereochemistry, conformer geometry, receptor contacts and molecular dynamics trajectories. **Check which stages ran for each candidate.** The quickstart checks geometry, while the benchmark below evaluates static poses. Neither includes a molecular dynamics study.

## Benchmark

We evaluated four language models on two public thioether macrocycle tasks from [AnewDesignBench](https://huggingface.co/datasets/AnewLabs/AnewDesignBench). The table reports **static scores out of 40**, averaged equally across models. The first two rows use the same initial proposal. The last three use the same pose optimizer.

| Method | BRD4 | IL-1β | Mean |
| --- | ---: | ---: | ---: |
| Single proposal, centroid placement | 0.00 | 0.00 | 0.00 |
| Single proposal, optimized pose | 15.00 | 8.67 | 11.83 |
| Best of four, optimized poses | 16.67 | 3.00 | 9.83 |
| PepPilot with iterative feedback | 18.33 | 11.00 | 14.67 |

The largest gap between PepPilot and best of four was on IL-1β. **Search budgets differed.** PepPilot recorded 275 builds across eight model–task pairs, compared with 32 for best of four. This comparison cannot isolate the effect of feedback from the effect of additional search. The full benchmark also assigns up to 60 points for dynamics, which we did not evaluate here.

![Static scores by model and target, with build counts for the two search strategies](docs/assets/peppilot_ablation_chart.svg)

To recompute the tables from the [published scores](examples/results/anewdesignbench_peptide_ablation.json) using only the Python standard library, run the following command from the repository root.

```bash
python examples/recompute_ablation_table.py
```

The [evaluation script](examples/evaluate_anewdesignbench_peptides.py) runs new model trials and requires separate access to the benchmark data and a model endpoint.

## Using a language model

For a local OpenAI-compatible server that supports tool calls, replace the model name and address below with your own.

```bash
peppilot agent "Check which residues form the ring in clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7) and explain which residues form the tail." \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B
```

For a hosted model, use `--api-key-env` to name the environment variable holding your key. Automatic fallback to other providers is disabled by default. Check where your data will be sent before submitting unpublished structures or sequences.

For MCP clients, run `peppilot mcp` over standard input and output. To register the server with Codex CLI, use `peppilot mcp --install-codex`.

## Resources and citation

- [Skills and adapters](skills/README.md) · [Computational workflows](docs/peptide/README.md) · [Examples](examples/README.md). Run `peppilot doctor` to check installed dependencies. Some workflows require external software or model weights.
- [Contributing](CONTRIBUTING.md). When reporting a problem, include a shareable input, the expected result and the output you observed.
- [Cite PepPilot](CITATION.cff) · [MIT license](LICENSE) · [Third-party acknowledgements](NOTICE).
