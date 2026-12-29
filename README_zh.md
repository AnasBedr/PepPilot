<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="160" />

# PepPilot（多肽领航员）

**面向环肽与交联双环肽的化学表示、物理门控结构核验与可追溯计算工具包（支持 CLI · Python SDK · MCP）**

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/版本-v0.3.1_Research_Preview-teal.svg)](CITATION.cff)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#30-秒快速上手与-fail-closed-拦截演示)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25_25_Tools-00A67E.svg)](#完整底层工具矩阵14-大原子级计算引擎--25-个-mcp-工具)
[![Skills](https://img.shields.io/badge/多肽技能库-25_个统一标准模块_(10_原生引擎_+_5_协议适配)-9B59B6.svg)](#统一标准三级分层技能库诚实分级与源码溯源)

[**English (`README.md`)**](README.md) · [**30 秒离线示例**](examples/quickstart_pipeline.py) · [**评分卡只读复算器**](examples/recompute_ablation_table.py) · [**协同共建与悬赏课题 (`CONTRIBUTING.md`)**](CONTRIBUTING.md) · [**引用规范 (`CITATION.cff`)**](CITATION.cff)

</div>

---

## ⚡ 30 秒快速上手与 Fail-Closed 拦截演示

PepPilot 将 **程序执行（`execution_status`）**、**产物哈希身份（`artifact_validation_status`）** 与 **独立物理化学核验（`scientific_validation_status`）** 严格分作三层验收——手性翻转、误突交联锚点或重复伪造 MD 复本均会直接拒绝交付（`deliverable: false`）。

```bash
# 同时支持标准纯 Wheel 安装（`pip install .`）与源码可编辑安装（`pip install -e .`），无需云端密钥
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. 通过案例：编译 TBMB 三臂交联双环肽 & 内部第 7 位 Cys 硫醚套索大环肽（BILN <-> HELM v2 无损往返）
peppilot compile "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --pH 7.4 --developability
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --pH 7.4 --developability

# 2. 被正确拒绝的负例：将 TBMB 交联臂错误挂在非 Met/Cys 残基（第 2 位 Ala）上，当场 Fail-Closed 拦截并给出明确原因
python -c "
import peppilot
try:
    peppilot.parse_notation('ac-G-A-R-M-K-V-M-nh2@TBMB(2,4,7)')
except ValueError as err:
    print('FAIL-CLOSED 拒绝原因:', err)
"

# 3. 运行 30 秒端到端离线流水线 & 一键复算已公开的基准测试评分表
python examples/quickstart_pipeline.py
python examples/recompute_ablation_table.py
```

---

## 🌟 核心定位与设计原则

与侧重多肽序列转换的 [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept) 及演示 MCP 多目标迭代的 [`Pepti-Agent`](https://github.com/houxuc-rgb/AgentPeptide) 相比，**PepPilot**（研究预览版 `v0.3.1`）首先定位为**可独立复核的复杂环肽与交联双环肽计算工具包**——确保分子跨工具处理后外部用户仍能精确核对分子拓扑身份、拒绝原因与证据谱系，并在此基础上提供可自由切换 LLM 的闭环研究底座：

1. **可无损往返的复杂大环/套索/双环多肽表示层（`src/peppilot/chemistry/notation.py`）**：
   - 支持 **首尾酰胺大环**、**二硫键环**、**侧链内酰胺环**、**$N$-氯乙酰-半胱氨酸硫醚环（`clac-...@thioether(1,k)`，含全环及内部 Cys 套索环 Lariat）** 与 **`TBMB / TATA / DBMB` 三臂交联双环肽** 的 **`BILN ↔ HELM v2` 双向确定性编译** 及 RDKit 原子图/生理 pH 电荷核验。
   - **明确标记 322 条单体支持范围**：内置 `322` 条 `pyPept` 单体表（`assets/pypept_monomers.csv`）支持目录检索与 `PepINVENT` CHUCKLES 掩码生成；原生 `BILN/HELM` 解析与 RDKit 全原子拓扑/微态电荷建图完整覆盖 `20` 种天然 L/D 氨基酸、全部主链 $N$-甲基化变体（`meX` / `medX`）、`8` 种高频药化非天然单体（`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`）及 `4` 类共价成环/交联化学。
2. **三层解耦物理验收与跨进程可对账谱系（`src/peppilot/jobs/` & `src/peppilot/infra/`）**：
   - `exit_code == 0` 绝不等同于科学有效：受控作业独立验证 `graph/1.0`、`conformer_geometry/1.0`、`complex_interface/1.0` 与 `md_stability/1.0`（强制去重 MD 复本路径与文件 SHA-256，防止重复文件刷高通过数）。
   - SHA-256 防篡改事件日志 `ScientificJournal` + 支持跨进程重启回溯的 `LineageGraph`（`lineage.json`）+ 幂等防重放的序贯 $e$-值认识论账本与 **ATMS 污染轮次依赖回滚**。
3. **默认本地隐私隔离的双开源智能体底座（`src/peppilot/agent/` & `src/peppilot/mcp/`）**：
   - 支持挂载至 **OpenAI Codex CLI / Claude Code**（25 个标准 MCP `2025-11-25` 工具）或直接运行纯 Python `PepPilotAgent`。
   - **默认零静默跨云外传**：配置本地模型（如 `http://127.0.0.1:8000/v1`）时，超时或限流**绝不静默转发至云端备用 API**（除非显式开启 `--allow-cloud-fallback`）；未安装 `rdkit` 等三维可选依赖的最小环境（`pip install .`）亦可正常启动 `peppilot doctor`、`peppilot dbs` 与 MCP 服务。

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
| **`pareto-lead-optimization`** | [`src/peppilot/design/generators.py`](src/peppilot/design/generators.py) & [`gaussian_process.py`](src/peppilot/infra/world_model/gaussian_process.py) *(61 KB)* | 双环交联锚点锁死保护的单体改构枚举 + 支持 `<`/`>` 删失标记的启发式异方差 GP 多目标排序 *(采用伪目标偏移与额外方差膨胀近似)* |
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

### 1. 12 大公开多肽数据库防混用契约与检索挂载说明（`peppilot dbs`）
`peppilot_list_public_dbs` 维护 **12 大公开多肽专库**的单位与实验层级防混用契约（例如强制将 `BDB` 噬菌体展示标注为 `E4` 富集读数，严禁混充 `E5` 平衡 $K_d$）；其中 **`peppilot_query_public_db` 当前支持 3 个库的统一检索**：**`CycPeptMPDB`**（需配置 `PEPPILOT_CYCPEPTMPDB_CSV`）、**`DBAASP`**（需配置 `PEPPILOT_DBAASP_DIR`）与 **`ChEMBL_Peptide`**（在线 REST 实时检索分子条目及带 `<`/`>`/`=` 关系的 $K_d/K_i/IC_{50}$ 测定记录）。本地未挂载的数据集默认严格返回 `status="unmounted"` 与 `0` 命中，绝不将示例数据混充本次查询命中。

### 2. 无损对接社区公认多肽评测基准（Zero Synthetic Toy Benchmarks）
PepPilot 不制造脱离实际的玩具榜单，其无损测量契约与防家族泄漏切分器（`src/peppilot/jobs/data.py` `measurement` & `check_split`）直接兼容社区主流公开基准：
- **大环肽跨膜渗透与口服药代评测**：[`CycPeptMPDB`](http://cycpeptmpdb.com/) 及默沙东 `PepThink-R1` 公开的 LogD / MRT / SIF 构效数据集；
- **靶点-多肽复合物结构恢复与从头 Binder 评测**：[`PepBDB`](http://huanglab.phys.hust.edu.cn/pepbdb/)、[`Propedia v2.3`](http://bioinfo.dcc.ufmg.br/propedia2/)、`BoltzGen` 环肽复合物基准与 [`AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 环肽任务；
- **抗菌活性 × 溶血毒性 × 溶解度多目标优化评测**：[`GRAMPA`](https://github.com/zswitten/Antimicrobial-Peptides)、[`DBAASP v3`](https://dbaasp.org/) 与 CMU `Pepti-Agent` 多目标任务。

### 3. 两项公开 `AnewDesignBench` 硫醚大环肽任务的探索性离线静态评分消融

为检验物理反馈闭环在不同底层模型上的行为，我们在 [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 公开释放的 **2 道硫醚（`C–S–C`）大环肽题目**（`cp-core-o60885-p3--thioether` [BRD4] 与 `cp-core-p01584-p1--thioether` [IL-1$\beta$]）上对比了 **4 款大模型底座**，统一由 **AnewLabs 未修改的官方 `tests/runtime/scorer.py::measure` 离线静态评分器**裁决（满分 `40.0` 分；单模型运行器：[`examples/evaluate_anewdesignbench_peptides.py`](examples/evaluate_anewdesignbench_peptides.py)，多模型汇总器：[`examples/aggregate_anewdesignbench_results.py`](examples/aggregate_anewdesignbench_results.py)，零依赖只读复算脚本：[`examples/recompute_ablation_table.py`](examples/recompute_ablation_table.py)，公开评分卡：[`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json)）：

- **实验设计与跨模块可复核性**：
  - `Arm 1` 为无姿态优化质心直放；`Arm 2`（单轮同工具）、`Arm 3`（`Best-of-4` 无反馈采样）与 `Arm 4`（`PepPilot` 闭环智能体，`max_steps=8`）均调用同一个生理 pH 三维大环与口袋摆姿态模块（`src/peppilot/design/pocket_docking.py`），并严格按本地 `environment/data/` 估分选出首个最高分候选提交官方静态评分器。公开评分卡中 `Arm 3` 与 `Arm 4` 的**全部 16 条入选 `clac-...@thioether(1,k)` 序列均已纳入回归测试（`tests/test_review_01_to_07_regressions.py`），100% 可由 `peppilot_compile_notation` 与 `HELM v2` 无损往返读回**。

| 可自由切换的底层 LLM 底座 | `Arm 1`: 质心直放<br/>*(无姿态优化)* | `Arm 2`: 单轮 +<br/>**相同 3D 摆姿态器** | `Arm 3`: Best-of-4 +<br/>**相同 3D 摆姿态器** *(4 次构建/题)* | **`Arm 4`: `PepPilot` 闭环（均分 / 40）**<br/>*(BRD4 [构建数] · IL-1$\beta$ [构建数] · 接触恢复率)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(官方 API)* | `0.00 / 40.0` | `10.67 / 40.0`<br/>*(`13.33` / `8.00`)* | `10.67 / 40.0`<br/>*(`13.33` / `8.00`)* | **`18.00 / 40.0`** *(`0.0` 碰撞)*<br/>*(BRD4 **`20.00`** [30次] · IL-1$\beta$ **`16.00`** [40次, Cys7套索] · **45.0% 恢复**)* |
| **`GLM-5.4`** *(火山引擎 Ark)* | `0.00 / 40.0` | `10.33 / 40.0`<br/>*(`10.00` / `10.67`)* | `8.33 / 40.0`<br/>*(`16.67` / `0.00`)* | **`15.00 / 40.0`** *(`0.0` 碰撞)*<br/>*(BRD4 `16.67` [48次, Cys7套索] · IL-1$\beta$ `13.33` [32次] · **37.5% 恢复**)* |
| **`Kimi-K3.1-Pro`** *(火山引擎 Ark)* | `0.00 / 40.0` | `12.00 / 40.0`<br/>*(`13.33` / `10.67`)* | `10.33 / 40.0`<br/>*(`20.00` / `0.67`)* | **`13.00 / 40.0`** *(`-5.0` 平均碰撞)*<br/>*(BRD4 **`20.00`** [25次] · IL-1$\beta$ `6.00`* [19次, 6/15套索, `-10`碰撞] · **45.0% 恢复**)* |
| **`DeepSeek-V4.1-Flash`** *(火山 Ark)* | `0.00 / 40.0` | `14.33 / 40.0`<br/>*(`23.33` / `5.33`)* | `10.00 / 40.0`<br/>*(`16.67` / `3.33`)* | **`12.67 / 40.0`** *(`-5.0` 平均碰撞)*<br/>*(BRD4 `16.67` [39次] · IL-1$\beta$ `8.67`* [42次, 7/15接触, `-10`碰撞] · **44.2% 恢复**)* |
| **8 组（4 模型 × 2 靶点）等权均值** | **`0.00 / 40.0`** | **`11.83 / 40.0`** | **`9.83 / 40.0`** *(共 32 次构建)* | **`14.67 / 40.0`** *(共 275 次构建 · 较 Arm 3 **5胜3平0负**；较 Arm 2 **6胜2负**)* |

> **实验变量透明说明与官方榜单客观边界**：
> - **分靶点收益异质性（`P01584` vs `O60885`）**：按靶点拆解 `Arm 3 (Best-of-4)` 与 `Arm 4 (PepPilot)`（可运行 `python examples/recompute_ablation_table.py` 直接复核）可见闭环收益存在显著任务差异：在 `O60885`（BRD4 口袋）上均分由 `16.67` 提升至 `18.33`（`+1.67`，`1胜3平0负`）；而在单轮采样极易脱靶的 `P01584`（IL-1$\beta$ 浅表蛋白互作界面）上均分由 `3.00` 提升至 `11.00`（`+8.00`，`4胜0平0负`），**约 82.8% 的累计分数增益来自 `P01584` 这一高难度任务**。
> - **搜索调用预算与提示空间说明**：由于单轮 Agent 回复可并行发起多次工具调用，`Arm 4` 在 8 轮上限内共记录 `275` 次三维构建（每题 `19–48` 次），约为 `Arm 3`（共 `32` 次，每题固定 `4` 次）的 `8.6` 倍；且任务提示中已明确说明允许使用 `D`-氨基酸与内部 `Cys` 套索环语法。因此更准确的表述是：**闭环流程在已给定的修饰与拓扑设计空间及更高构建吞吐下，利用逐轮缺失接触反馈稳定选出了高分 `D`-氨基酸与套索环候选**（若事后截取 `Arm 3` 与 `Arm 4` 各自前 4 次构建的最高本地代理分，均值为 `12.00` vs `14.33`；**在严格相等的计算/构建预算下，检验历史反馈能否在更多未见靶点上持续优于独立采样策略**是下一阶段最核心的科学评测问题）。
> - **与官方完整榜单（`>= 85 / 100` 通关线）的关系**：AnewDesignBench 完整环肽榜单共 `10` 道题，总分由 **40 分静态接触 + 60 分私有云 `AnewMD` 10 ns 轨迹稳定性**构成，总分 **`>= 85` 才计为 Pass**（7 款受测通用大模型中有 5 款在环肽赛道通过率为 `0.0%`）。当前公开的 `2` 道题静态最高得分为 `20.00 / 40.0`（纯 CPU 刚体构象放置）——若静态得分不变，即便动态项拿满 60 分上界也仅为 `80.0 / 100`（按二值通关率仍为 `0%`），这直接明确了 [`CONTRIBUTING.md`](CONTRIBUTING.md) Bounty #1（串联 GPU `Boltz-2` 柔性诱导契合 + `OpenMM` 10 ns MD 精修）的工程攻关靶心。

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
