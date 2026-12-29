<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="160" />

# PepPilot（多肽领航员）

**面向多肽、大环肽与交联双环肽发现的开源证据驱动科学智能体操作系统（双开源底座 × 全模型自由切换 × 11 大开源生态融合）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#快速上手)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25_25_Tools-00A67E.svg)](#完整底层工具矩阵14-大原子级计算引擎--25-个-mcp-工具)
[![Agent Base](https://img.shields.io/badge/Agent底座-开源_Codex_CLI_%7C_原生_Python_Agent-FF6B35.svg)](#双引擎开源-agent-底座与-100-底层-llm-自由切换)
[![LLM Agnostic](https://img.shields.io/badge/底层模型-DeepSeek_%7C_Qwen本地vLLM_%7C_Claude_%7C_GPT-purple.svg)](#如何自由切换底层-llm零厂商锁定)
[![Skills](https://img.shields.io/badge/多肽技能库-25_个统一标准模块_(10_原生引擎_+_5_协议适配)-9B59B6.svg)](#统一标准三级分层技能库诚实分级与源码溯源)

[**English (`README.md`)**](README.md) · [**协同共建与悬赏课题 (`CONTRIBUTING.md`)**](CONTRIBUTING.md) · [**智能体宪章 (`AGENTS.md`)**](AGENTS.md) · [**30 秒零门槛示例**](examples/quickstart_pipeline.py) · [**原子级计算契约**](docs/peptide/README.md) · [**可复现容器规范**](containers/peppilot/Dockerfile)

</div>

---

## 🌟 为什么选择 PepPilot？

多数生信/多肽大模型智能体只是“用 Prompt 串联脚本”，把 **`exit_code == 0` 等同于科学结论成立**——裸写环肽 SMILES 极易翻转 $L/D$ 手性中心、突变扫描会误伤双环肽交联锚点、把噬菌体展示丰度或对接打分混同于平衡解离常数 $K_d$、且在遇到湿实验 `<`/`>` 检测限删失（Censoring）或固相合成（SPPS）困难序列时束手无策。

**PepPilot** (`peppilot`) 是一套**零商业绑定、集齐开源社区 11 大顶尖多肽/蛋白工具生态、并以物理化学独立校验和因果记忆兜底的多肽发现操作系统**：

1. **双开源 Agent 运行时（100% 自由切换任意底层 LLM）**：
   - 既可作为 **开源 OpenAI Codex CLI**（Apache-2.0 本地终端 Agent 框架，绝非闭源商业黑盒）与 **Claude Code** 的原生 **MCP `2025-11-25` 内核**；
   - 也内置**纯 Python 独立智能体 `PepPilotAgent`（`peppilot agent "..."`）**，支持一行命令直连 **DeepSeek-V3/V4/R1（官方或火山引擎 Ark）、纯内网 vLLM/SGLang/Ollama 部署的 Qwen3/Llama-3.3、Claude 或 GPT**。
2. **因果四层记忆与防篡改证据闭环内核**（`PepPilot` 自研原生内核，100% 纯 Python 标准库）：
   - 防篡改 SHA-256 哈希链账本 `ScientificJournal` + 有向无环谱系回溯 `LineageGraph`；
   - **四层因果科学记忆**（`Working → Episodic → Semantic → Procedural`，带双重稳健 Catoni-AIPW 因果经验晋升门禁）；
   - **Anytime-Valid Tobit 序贯 $e$-值假设检验** + 污染实验轮次 **ATMS 自动依赖回滚** + 支持 `<`/`>` 删失观测的**异方差 Tobit-EI 高斯过程**。
3. **全生命周期多肽/大环/双环化学引擎 + 11 大开源多肽生态深度整合**：
   - **正向 BILN ↔ HELM v2 确定性编译**（整合勃林格殷格翰 **`pyPept` 322 种官方单体库** + **TBMB/TATA/DBMB 三臂交联双环肽**）与 **逆向环肽 SMILES → 氨基酸单体/成环图拆解**（整合 DFW Lab **`cyclicpeptide`**）；
   - **靶点条件从头生成协议**：打通 MIT **`BoltzGen`**、**`BindCraft`**、**`Rosetta GenKIC`** 与 Adaptyv Bio **`RFdiffusion / LigandMPNN / Chai-1 / Protein-QC`**；
   - **多步组合药化优化与固相合成方案规划**：结合 **Tobit-EI GP**、**MCTS 蒙特卡洛树搜索**（MacromNex **`highplay_mcp`** 架构，支持 2–4 步组合 N-甲基化 + D-氨基酸 + NNAA 搜索）、阿斯利康 **`PepINVENT` CHUCKLES 掩码单体填补**，以及 MIT **`ndharms/peptide-agent`（980 条真实文献合成/自组装数据库）+ Fmoc-SPPS 缩合/切割/大环化路线诊断**；
   - **14 大底层物理化学计算引擎**（`RDKit`、`Boltz-2`、`GFN2-xTB`、`P2Rank`、`DiffDock`、`AMBER ff14SB/TLEaP + OpenMM`、`Vina`、`CPMP`）+ **四阶段确定性物理化学 Validator**。

---

## 🏗️ 双引擎开源 Agent 底座与 100% 底层 LLM 自由切换

<p align="center">
  <img src="docs/assets/peppilot_architecture_zh.svg" alt="PepPilot 全栈系统架构图" width="100%" />
</p>

### 如何自由切换底层 LLM（零厂商锁定）

```bash
# 1. 连接纯内网本地 vLLM / Ollama（如 Qwen3-32B，零 API 成本，数据不出机房）
peppilot agent "编译 ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)，执行 3 步 MCTS 组合优化并给出 Fmoc-SPPS 固相合成路线" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# 2. 连接 DeepSeek 官方或火山引擎 Ark
peppilot agent "检索 CycPeptMPDB 中 PAMPA > -5.0 的 N-甲基化环肽并拆解其 SMILES 骨架特征" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# 3. 开源 Codex CLI 终端底座（在 ~/.codex/config.toml 中可配置任意 OpenAI 兼容模型地址）
peppilot mcp --install-codex
codex
```

---

## 🧩 统一标准三级分层技能库（诚实分级与源码溯源）

PepPilot 采用**唯一一套干净透明的 `skills/` 目录标准**（彻底清零乱码哈希目录与兆级静态 JSON 注册表），并**诚实区分“自研重型可执行引擎”、“第三方工具协议适配器”与“开放共建悬赏课题”**（详见 [`skills/README.md`](skills/README.md) 与 [`CONTRIBUTING.md`](CONTRIBUTING.md)）：

### Tier 1 — 自研原生可执行多肽计算引擎（`skills/native/` · `10` 个 Heavy-CLI 核心技能）
*全部由 `src/peppilot/` 下扎实本地化学、物理几何或深度学习模块支撑（支持 `--describe` 契约自省、JSON `stdin` 与 SHA-256 回执）：*

| 技能 ID (`skills/native/`) | 底层实现源码模块与开源溯源 | 本地实质执行的物理/化学/模型计算 |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`src/peppilot/engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) & [`tbmb_parameter_source.py`](src/peppilot/engines/tbmb_parameter_source.py) *(515 KB)* | 三臂 `TBMB/TATA/DBMB` 双环骨架多构象 AMBER RESP 力场参数封装（`MSU/TMB`）、受体与口袋审计、`DiffDock/Vina` 及分段 `OpenMM` MD 契约 |
| **`crosslinked-peptide-structure`** | [`src/peppilot/engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) & [`_crosslinked_impl/`](src/peppilot/engines/_crosslinked_impl) *(173 KB)* | 交联多肽权威原子拓扑图 + 三维 `RDKit ETKDGv3` 构象系综采样、手性/几何独立校验与 `Boltz-2 / GFN2-xTB` 精修流水线 |
| **`pocket-macrocycle-docking`** | [`src/peppilot/design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) *(35.6 KB，PepPilot 自研)* | 三维硫醚大环与内部 Cys 套索环构建（支持 `L/D`、`N-Me`、pH 7.4 电离）+ 128 空腔网格避碰旋转与 `ProLIF` 相互作用精修 |
| **`biln-helm-compiler`** | [`src/peppilot/chemistry/notation.py`](src/peppilot/chemistry/notation.py) *(44.5 KB，融合勃林格殷格翰 [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept) 322 单体)* | `BILN ↔ HELM v2` 双向确定性编译，支持 L/D、N-甲基化、NNAA、大环与 `TBMB/TATA/DBMB` 双环肽 → RDKit 权威拓扑与 bRo5 |
| **`four-stage-physics-validator`** | [`src/peppilot/validators/suite.py`](src/peppilot/validators/suite.py) *(27.4 KB，PepPilot 自研)* | `RDKit` 确定性手性保持、共价键长、反式酰胺平面（$\omega$）、重原子碰撞、界面接触与 MD 稳定性四阶段门控 |
| **`pareto-lead-optimization`** | [`src/peppilot/design/generators.py`](src/peppilot/design/generators.py) & [`gaussian_process.py`](src/peppilot/infra/world_model/gaussian_process.py) *(61 KB)* | 双环交联锚点锁死保护的单体改构枚举 + 支持 `<`/`>` 删失实验数据的异方差 **Tobit-EI 高斯过程**多目标推荐 |
| **`esm2-local-scorer`** | [`skills/native/esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) *(8.2 KB，Meta `ESM-2`)* | 本地 GPU/CPU `ESM-2` 伪对数似然（$\Delta\text{LL}$）零样本突变演化适应度打分 |
| **`peptide-biophysics-gate`** | [`skills/native/peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) *(6.4 KB)* | 零外部依赖 CPU 净电荷、Eisenberg 两亲螺旋疏水矩、胰蛋白酶/糜蛋白酶切位点与溶血风险快筛 |
| **`cyclicpeptide-graph-analyzer`** | [`src/peppilot/ecosystem.py`](src/peppilot/ecosystem.py) *(融合 DFW Lab [`cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide))* | 逆向环肽/分支肽 SMILES → 氨基酸单体边界、N-甲基化位点、CIP 手性中心与大环环尺寸图拆解 |
| **`public-peptide-db-retriever`** | [`src/peppilot/datasets/hub.py`](src/peppilot/datasets/hub.py) *(21.7 KB，PepPilot 自研)* | 带单位换算、删失保留与方法学防混入护栏的 `CycPeptMPDB`（8,466 条实测环肽）、`DBAASP v3` 与 `ChEMBL` 检索 |

### Tier 2 — 开源生态协议与文献检索适配器（`skills/adapters/` · `5` 个可执行适配器）
*诚实标明边界：用于生成第三方重型引擎的标准输入配置/XML 或执行快速启发式预探索：*

| 适配器 ID (`skills/adapters/`) | 对接的外部开源生态 | 职责边界与诚实说明 |
| :--- | :--- | :--- |
| **`boltzgen-macrocycle-adapter`** | MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) | 生成经 RDKit 拓扑校验的靶点热点条件化环肽/二硫键肽/TBMB 双环肽 `BoltzGen` YAML 规范 |
| **`rosetta-bindcraft-adapter`** | MacromNex `rosetta_kic_mcp` & [`BindCraft`](https://github.com/martinpacesa/BindCraft) | 生成标准 RosettaScripts `GenKIC` / `PeptideCyclizeMover` 闭环精修 XML 与 `BindCraft` 环肽 Binder JSON 配置 |
| **`pepinvent-chuckles-adapter`** | 阿斯利康 [`MolecularAI/PepINVENT`](https://github.com/MolecularAI/PepINVENT) | 检索 322 种 `pyPept` 单体并将掩码槽位（`?`）格式化为 `PepINVENT` CHUCKLES 字符串与强化学习配置 |
| **`spps-synthesis-rag-adapter`** | MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent) *(980 条文献库)* | Fmoc-SPPS 困难缩合/切割/大环化路线规则诊断 + 980 条文献实验条件相似检索 |
| **`mcts-heuristic-explorer`** | MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp) | 基于 bRo5/N-Me/手性启发式代理分数的快速 UCT 组合树搜索 *(升级为三维物理打分 Rollout 已列入 [`CONTRIBUTING.md`](CONTRIBUTING.md) Bounty #2)* |

### Tier 3 — 社区精选设计工作流 SOP（`skills/community/adaptyvbio/` · `10` 个模块）与开放共建悬赏
- **10 个来自 Adaptyv Bio [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (MIT) 的官方设计 SOP**：`protein-qc`、`binder-design`、`boltzgen`、`bindcraft`、`chai`、`ligandmpnn`、`proteinmpnn`、`rfdiffusion`、`ipsae`、`cell-free-expression`。
- **5 大开放协同共建课题（详见 [`CONTRIBUTING.md`](CONTRIBUTING.md)，欢迎提 PR 并共同署名技术报告）**：GPU `Boltz-2 + OpenMM` 诱导契合冲击 `AnewDesignBench` 10 题全集、三维物理驱动的 MCTS 搜索、全碳订书肽/拟肽 RESP 力场参数包、新增 `Tier 1` 溶血/半衰期/质谱技能，以及 `PepPilot-Reasoner` 闭环轨迹微调。

---

## 🛠️ 完整底层工具矩阵：14 大原子级计算引擎 + 25 个 MCP 工具

### A. 14 个源码哈希锁定的原子级多肽计算引擎（`peppilot catalog`）

| 计算阶段 | 工具名称 | 底层科学引擎 | 强制执行的物理化学契约 |
| :--- | :--- | :--- | :--- |
| **1. 共价交联拓扑** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | 权威原子图、封端（`Ac`/`NH2`）、pH 微态电荷（含 `+1` 硫鎓锚点）、手性与 `TBMB`/`TATA`/二硫键交联图 |
| **2. 构象与复合物采样** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit ETKDGv3**<br/>**Boltz-2** | 大环距离几何采样 + Boltz-2 扩散 3D 坐标提案，严格投影回 RDKit 权威拓扑图 |
| **3. 半经验量子化学与聚类** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | 两阶段（`normal` → `tight`）隐式溶剂 QM 几何优化、断点续跑与重原子 RMSD 最远点聚类 |
| **4–5. 受体、口袋与盲对接** | `prepare_receptor` · `detect_pockets` · `diffdock_screen` | **BioPython** · **P2Rank** · **DiffDock** | 链/显式辅因子保留审计、P2Rank 口袋质心假设与全局扩散对接 |
| **6–7. RESP 力场松弛与复评分** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` · `vina_refine` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** · **Vina** | 经审核多构象 RESP 参数包（`MSU/NMU/CMU/TMB`）、显式连接 `SD-CM` 共价键、OpenMM 受限松弛与局部 Vina 精修 |
| **8. 透膜性与分段生产 MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(独立准入门控)* | **CPMP**<br/>**OpenMM CUDA/CPU** | PAMPA/Caco-2/MDCK/RRCK 透膜预测 + 3 复本 1 ns 分段哈希校验可重启 NPT 分子动力学 |

### B. 25 个 MCP `2025-11-25` 智能体工具（`peppilot-mcp`）

| 能力域 | MCP 工具名称（`peppilot_*`） |
| :--- | :--- |
| **正向编译与逆向环肽图拆解** | `peppilot_compile_notation`, `peppilot_reverse_decompose_smiles`, `peppilot_score_developability` |
| **12 大公开多肽专库检索** | `peppilot_list_public_dbs`, `peppilot_query_public_db` |
| **从头设计、3D 口袋大环构建、GP、MCTS 与固相合成** | `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_build_pocket_macrocycle`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch`, `peppilot_mcts_optimize`, `peppilot_synthesis_plan`, `peppilot_ecosystem_bridge` |
| **四阶段物理化学独立门控** | `peppilot_validate_stage` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`) |
| **两级零信任受控长作业** | `peppilot_catalog_domain_tools`, `peppilot_job_profiles`, `peppilot_job_submit`, `peppilot_job_manage` |
| **Heavy-CLI 可插拔技能运行时** | `peppilot_search_skills`, `peppilot_read_skill`, `peppilot_run_skill` |
| **认识论假设、四层因果记忆与谱系** | `peppilot_epistemic_claim`, `peppilot_causal_memory`, `peppilot_fork_audit`, `peppilot_backtrack_lineage` |

---

## 🗄️ 12 大公开多肽数据库与社区权威评测集对接

### 1. 12 大公开多肽数据库语义与防混用护栏（`peppilot dbs`）
内置 **`CycPeptMPDB`（8,466 条实测大环肽透膜库）**、**`DBAASP v3`（22,000+ 抗菌/溶血活性库）**、**`GRAMPA`**、**`ChEMBL_Peptide`（在线 REST）**、**`PepBDB`**、**`Propedia v2.3`**、**`BioLiP2`**、**`CyclicPepedia`**、**`BDB`（噬菌体展示富集库，强制标注 `E4` 严禁混充 `E5` $K_d$）**、**`THPdb2`**、**`BIOPEP-UWM`** 与 **`RCSB/UniProt`**。

### 2. 无损对接社区公认多肽评测基准（Zero Synthetic Toy Benchmarks）
PepPilot 不制造脱离实际的玩具榜单，其无损测量契约与防家族泄漏切分器（`src/peppilot/jobs/data.py` `measurement` & `check_split`）直接兼容社区主流公开基准：
- **大环肽跨膜渗透与口服药代评测**：[`CycPeptMPDB`](http://cycpeptmpdb.com/) 及默沙东 `PepThink-R1` 公开的 LogD / MRT / SIF 构效数据集；
- **靶点-多肽复合物结构恢复与从头 Binder 评测**：[`PepBDB`](http://huanglab.phys.hust.edu.cn/pepbdb/)、[`Propedia v2.3`](http://bioinfo.dcc.ufmg.br/propedia2/)、`BoltzGen` 环肽复合物基准与 [`AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 环肽任务；
- **抗菌活性 × 溶血毒性 × 溶解度多目标优化评测**：[`GRAMPA`](https://github.com/zswitten/Antimicrobial-Peptides)、[`DBAASP v3`](https://dbaasp.org/) 与 CMU `Pepti-Agent` 多目标任务。

### 3. 官方 `AnewDesignBench` 硫醚大环肽任务：4 模型 × 4 实验臂零泄漏全公平消融实测（含官方榜单客观复盘）

依托 PepPilot **100% 自由切换底层大模型**的架构优势，我们在 [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 公开的全部 **2 个硫醚（`C–S–C`）交联大环肽任务**上，对 **4 款主流国产满血旗舰与轻量模型（`DeepSeek-V4-Pro`、`GLM-5.4`、`Kimi-K3.1-Pro`、`DeepSeek-V4.1-Flash`）** 开展了**严格零泄漏、同三维摆姿态器（Apples-to-Apples）的 4 臂受控消融评测**，全部候选统一由 **AnewLabs 官方未修改的 `tests/runtime/scorer.py::measure` 盲评器**裁决（`RDKit` + `ProLIF 2.2.3`，**离线静态接触满分 `40.0` 分**；复现脚本：[`examples/evaluate_anewdesignbench_peptides.py`](examples/evaluate_anewdesignbench_peptides.py)，4 模型 × 4 实验臂完整评分卡：[`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json)）：

- **绝对公平与零数据泄漏保证（Zero-Leakage Apples-to-Apples Protocol）**：
  - **零参考结构泄漏 & 零测试集挑优泄漏**：全程设立运行时物理隔离墙（访问 `tests/` 或 `solution/` 直接抛 `PermissionError`）；多采样组 `Arm 3 (Best-of-4)` 与 `Arm 4 (PepPilot Agent)` **严格仅凭本地 `environment/data/` 物理反馈选出唯一最终 `candidate.mae`**，最后统一送交官方 `scorer.py::measure` 盲评 **1 次**。
  - **同三维摆姿态器严格剥离对照（`Arm 2` vs `Arm 3` vs `Arm 4`）**：`Arm 2`（单轮 LLM）、`Arm 3`（4 次独立无反馈盲采 `Best-of-4`）与 `Arm 4`（原装 25 工具 `PepPilot Closed-Loop Agent`，`max_steps=8`）**共享分毫不差的同一个生理 pH 7.4 三维大环构象采样与口袋避碰摆姿态器**（`src/peppilot/design/pocket_docking.py`，原生支持 L/D 手性、N-甲基化与内部 Cys 套索硫醚环），100% 纯粹剥离出 `PepPilot` 多轮因果物理反馈与拓扑工程推理的净增益！

| 可自由切换的底层 LLM 底座 | `Arm 1`: 裸模型质心直放<br/>*(无 3D 旋转避碰)* | `Arm 2`: 单轮 LLM +<br/>**相同 3D 摆姿态器** | `Arm 3`: Best-of-4 +<br/>**相同 3D 摆姿态器** | **`Arm 4`: `PepPilot` 闭环智能体（均分 / 40）**<br/>*(BRD4 · IL-1$\beta$ · 平均接触恢复率)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(官方 API `deepseek-v4-pro`)* | `0.00 / 40.0`<br/>*(100% 合规 · 碰撞 `-1880`)* | `10.67 / 40.0`<br/>*(26.7% 恢复 · `0.0` 碰撞)* | `10.67 / 40.0`<br/>*(26.7% 恢复 · `0.0` 碰撞)* | **`18.00 / 40.0`** 🏆 *(较 Arm 3 **`+68.8%`** · `0.0` 碰撞)*<br/>*(BRD4 **`20.00`** [6/12] · IL-1$\beta$ **`16.00`** 🏆 [6/15 套索环] · **45.0% 恢复**)* |
| **`GLM-5.4`** *(火山引擎 Ark `glm-5-4-261123`)* | `0.00 / 40.0`<br/>*(100% 合规 · 碰撞 `-2170`)* | `10.33 / 40.0`<br/>*(25.8% 恢复 · `0.0` 碰撞)* | `8.33 / 40.0`<br/>*(30.8% 恢复 · `-10` 碰撞)* | **`15.00 / 40.0`** *(较 Arm 3 **`+80.0%`** · 较 Arm 2 **`+45.2%`** · `0.0` 碰撞)*<br/>*(BRD4 `16.67` [5/12 套索环] · IL-1$\beta$ **`13.33`** [5/15] · **37.5% 恢复**)* |
| **`Kimi-K3.1-Pro`** *(火山引擎 Ark `kimi-k3-1-pro`)* | `0.00 / 40.0`<br/>*(100% 合规 · 碰撞 `-2245`)* | `12.00 / 40.0`<br/>*(30.0% 恢复 · `0.0` 碰撞)* | `10.33 / 40.0`<br/>*(38.3% 恢复 · `-5` 碰撞)* | **`13.00 / 40.0`** *(较 Arm 3 **`+25.8%`** · **45.0% 恢复**)*<br/>*(BRD4 **`20.00`** 🏆 [6/12] · IL-1$\beta$ `6.00`* [6/15 套索环，1 对边缘碰撞])* |
| **`DeepSeek-V4.1-Flash`** *(火山 Ark `deepseek-v4-1-flash`)* | `0.00 / 40.0`<br/>*(100% 合规 · 碰撞 `-2430`)* | `14.33 / 40.0`<br/>*(35.8% 恢复 · `0.0` 碰撞)* | `10.00 / 40.0`<br/>*(37.5% 恢复 · `-5` 碰撞)* | **`12.67 / 40.0`** *(较 Arm 3 **`+26.7%`** · **44.2% 恢复**)*<br/>*(BRD4 `16.67` [5/12] · IL-1$\beta$ `8.67`* [**7/15 = 46.7%** 接触，1 对边缘碰撞])* |

> **对标 `AnewDesignBench` 官方公开排行榜的诚实复盘与核心科学发现（Radical Honesty）**：
> - **为什么裸模型（`Arm 1`）全为 `0.00` 且无反馈盲采 `Best-of-4`（`Arm 3`）停滞不前**：在 Anew Labs 官方公布的完整 Harbor 排行榜（总分 `100` 分 = `40` 静态接触分 + `60` 私有云 `AnewMD` 10 ns 轨迹保持分，总分 **`>= 85/100` 才计为 Pass**）上，**7 个受测顶尖通用模型中有 5 个（含裸 `DeepSeek V4.1` [`0.0%`]、`GPT-6 Astra` [`0.0%`]、`Claude Opus 5` [`0.0%`]、`Qwen4 Max` [`0.0%`]）在大环肽赛道通过率为 `0.0%`**（仅 `Gemini 4 Neon` [`30.0%`] 与 `Kimi K3.1` [`10.0%`] 破零）。更重要的是，我们的 `Arm 3` 证明：**哪怕给裸模型配上完全相同的 3D 口袋摆姿态器，没有多轮物理反馈地盲猜 4 次（`8.33–10.67 / 40.0`）也完全无法稳定超越单轮生成**。
> - **多轮闭环自主解锁“D-氨基酸 + 内部 Cys 套索环（Lariat）”拓扑突破（`Arm 4`）**：在全部 4 款模型底座上，`PepPilot` 闭环智能体均取得**全场最高的靶点关键相互作用恢复率（`37.5%–45.0%`）**，总分全面超越同工具 `Best-of-4` 达 **`+25.8%` 至 `+80.0%`**！其中满血推理旗舰 **`DeepSeek-V4-Pro`（均分 `18.00 / 40.0`，`0.0` 碰撞、`0.0` 顺式酰胺，领先轻量 `Flash` `+42.1%`）** 根据逐轮缺失盐桥/氢键物理反馈，在 BRD4 上自主设计出含双 D-氨基酸的 9 肽 `clac-W-L-Y-dK-N-dQ-F-V-C@thioether(1,9)`（**`20.00 / 40.0`**），更在最难的分散界面靶点 **IL-1$\beta$** 上自主跳出首尾大环定势、发明**第 7 位内部 Cys 闭环 + 4 残基双酸性套索侧尾的 11 肽 `clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)`**，一举把接触数从 `3/15` 翻倍至 **`6/15`（`16.00 / 40.0`，同工具对照组 `8.00` 的整整 `2.0×` 倍！）**。
> - **与官方 `>= 85/100` 通关线的客观差距与下一步方向**：本评测中的 `peppilot_build_pocket_macrocycle` 仅使用**纯 CPU 快速 RDKit `ETKDGv3` 刚体构象采样**（不含官方非公开的 `AnewMD` 云端 60 分模拟，亦未开启多小时 GPU 诱导契合柔性精修），`18.00 / 40.0`（`45.0%` 静态接触恢复）距离冲击 `>= 85/100` 通关线所需的 `~34+/40` 静态分仍有显著距离；在重度生产任务中串联 PepPilot 受控作业内的 GPU `Boltz-2 / Chai-1` 柔性共折叠 + `OpenMM AMBER ff14SB` 口袋诱导契合松弛，是冲击 SOTA 通关率的核心演进方向。

---

## 🔌 极速可扩展性：5 分钟扩展新单体、新技能或外部 GPU 大模型

1. **零代码侵入添加 Heavy-CLI 新技能（`skills/native/<your-skill>/` 或 `skills/adapters/<your-skill>/`）**：
   放入 `SKILL.md` + `scripts/run.py`（支持 `--describe` 与 JSON `stdin`），自动接入 `peppilot_search_skills` / `peppilot_run_skill` 并在 `ProcessScope` 沙箱内记录 SHA-256 账本与谱系图。
2. **一行配置扩展新型非天然氨基酸与多臂交联剂（`notation.py` & `assets/pypept_monomers.csv`）**：
   向 `NNAA_MONOMERS` 或 `CROSSLINK_COMPONENTS` 添加 SMILES 模板即可立刻打通 BILN/HELM 编译、MCTS 组合搜索与 RDKit 拓扑验证。
3. **热插拔任意外部 GPU 预测器/生成器（`SubprocessWorldModelAdapter`）**：
   通过标准 JSON-stdio 协议接入独立 Conda/Docker 环境中的 `ESM-3`、`Chai-1`、`ProTEUS` 或自研 QSAR 模型，零主包依赖污染。
4. **注册新物理化学阶段 Validator（`src/peppilot/validators/suite.py`）**：
   向 `VALIDATOR_REGISTRY` 注册确定性核验函数即可用于受控作业准入把关。

---

## 🚀 快速上手

```bash
# 1. 标准安装（同时支持非 editable `pip install .` 与开发模式 `pip install -e .`）并运行 30 秒离线快速入门流水线
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"
peppilot doctor
python examples/quickstart_pipeline.py

# 2. 正向编译 TBMB 双环肽 & 逆向拆解未知大环肽 SMILES
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability
peppilot decompose "CC(=O)N[C@@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N"

# 3. 运行多步 MCTS 组合优化 & Fmoc-SPPS 固相合成路线与文献检索
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 4. 一键挂载到开源 Codex CLI（或直接用 `peppilot agent "..."` 连接任意 LLM）
peppilot mcp --install-codex
codex

# 5. 运行纯血 PepPilot 物理化学、原子级引擎契约、四阶段 Validator 与开源生态测试套件
pytest tests/ -q
```

## 📄 开源协议与致谢

本项目基于 **MIT License** 开源发布，致谢并整合了 `Boehringer-Ingelheim/pyPept`、`dfwlab/cyclicpeptide`、`adaptyvbio/protein-design-skills`、`MolecularAI/PepINVENT`、`MSDLLCpapers/PepThink-R1`、`houxuc-rgb/AgentPeptide`、`ndharms/peptide-agent`、`HannesStark/boltzgen`、`martinpacesa/BindCraft` 及 `MacromNex` 的开源工具、协议与技能规范。
