<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="148" />

# PepPilot（多肽领航员）

### **物理门控的大环肽与交联双环肽闭环设计智能体**

*将靶点结构与实验构效约束转化为经原子级拓扑核验、三维口袋对接与固相合成评估的环肽候选分子——支持自由切换任意本地或云端大模型。*

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/版本-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#30-秒快速上手)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP_智能体总线-25_工具_&_25_技能-059669.svg)](#模块化多肽技能库与原子级引擎)

[**English (`README.md`)**](README.md) · [**30 秒上手**](#30-秒快速上手) · [**核心机制**](#为什么需要-peppilot) · [**基准评测与消融**](#基准评测与闭环消融分析) · [**协同共建与开放悬赏 (`CONTRIBUTING.md`)**](CONTRIBUTING.md) · [**引用规范 (`CITATION.cff`)**](CITATION.cff)

</div>

---

<p align="center">
  <img src="docs/assets/peppilot_architecture_zh.svg" alt="PepPilot 物理门控闭环多肽设计智能体架构" width="100%" />
</p>

## PepPilot 是干什么的？

通用大模型在设计**非天然修饰环肽与双环肽**时极易产生“化学幻觉”——写错 `D`-氨基酸手性中心、弄断大环闭合键、在优化中误把共价交联锚点突变掉，或者把严重空间碰撞的三维构象当成成功结果交付。

**PepPilot** 是一个专为**大环肽、套索肽（Lariat）与三臂交联双环肽**打造的**开源科学智能体（Scientific Agent）与 MCP 运行时**：

- **让 Agent 真正懂复杂非天然多肽化学**：原生编译与改构 `D`-氨基酸、主链 $N$-甲基化（`meX`）、高频药化非天然氨基酸、内部半胱氨酸硫醚套索环（`clac-...@thioether(1,k)`）以及 `TBMB / TATA / DBMB` 三臂交联双环肽（`BILN ↔ HELM v2` 无损双向编译）。
- **四阶段 Fail-Closed 独立物理门控（拒绝“跑通脚本即算对”）**：每个候选分子必须依次通过 **① 手性与交联拓扑图**、**② 三维键长与反式酰胺（$\omega$）平面**、**③ 靶点口袋范德华碰撞与 `ProLIF` 相互作用**、**④ SHA-256 防伪去重多复本 MD 稳定性** 四道硬核验；未通过时自动生成结构化诊断（碰撞原子对、缺失盐桥等），驱动智能体下一轮定向修正。
- **100% 大模型自由切换与内网隐私隔离**：既可独立运行 `peppilot agent "..."`，也可通过标准 **MCP `2025-11-25`** 一键挂载到 **OpenAI Codex CLI / Claude Code**。配置本地模型（`vLLM` / `Ollama` / `SGLang`）时**默认严禁跨云回退外传数据**（除非显式开启 `--allow-cloud-fallback`）。

### 一条命令能完成哪些多肽科研任务？

| 典型场景 | 示例命令 / Agent 指令 | PepPilot 自动执行与严格核验的内容 |
| :--- | :--- | :--- |
| **1. 靶点口袋大环/套索肽闭环设计** | `peppilot agent "针对 IL-1β 口袋 receptor.mae 设计硫醚套索环肽并补齐缺失盐桥"` | 构建全氢生理 pH 三维硫醚/套索大环（支持 `L/D`、`N-Me`），执行 128 姿态空腔避碰旋转与 `ProLIF` 接触诊断，按缺失接触多轮迭代改构。 |
| **2. 交联双环肽锚点锁死多目标优化** | `peppilot optimize "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"` | 自动锁死 `TBMB(2,5,8)` 三个硫鎓交联锚点，枚举抗蛋白酶切 `D`-AA / `N-Me` / NNAA 改构体，并用支持 `<`/`>` 删失数据的 GP 或 MCTS 排序。 |
| **3. 复杂环肽双向编译与成药性审计** | `peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --developability` | `BILN ↔ HELM v2` 无损互转、RDKit 原子拓扑与微态电荷核验，评估 bRo5 被动透膜指数与胰/糜蛋白酶切风险位点。 |
| **4. 固相合成路线诊断与公开构效检索** | `peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"` | 诊断 Fmoc-SPPS 困难缩合位点与高稀成环条件，匹配 980 条文献先例，并按防混用契约检索 `CycPeptMPDB` / `DBAASP` / 在线 `ChEMBL` 活性。 |

---

## 30 秒快速上手

直接支持标准 `pip install`（纯 Wheel 安装与源码 `-e` 安装均已完整内置全部 **25 个多肽技能**、**14 个原子级引擎契约**及单体/合成文献库；离线化学编译与三维构象门控无需任何 API Key）：

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. 运行 10 秒端到端三维快速示例（TBMB 双环编译 -> 删失感知 GP -> 三维套索大环构象几何门控）
python examples/quickstart_pipeline.py

# 2. 直观体验 Fail-Closed 物理拦截（将 TBMB 交联臂错挂在第 2 位 Ala 上时当场拦截并给出原因）
python -c "
import peppilot
spec = peppilot.parse_notation('clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)', verify_rdkit=True)
print('已核验套索环 HELM:', spec.canonical_helm)

try:
    peppilot.parse_notation('ac-G-A-R-M-K-V-M-nh2@TBMB(2,4,7)')  # 第 2 位是 Ala 而非 Met/Cys！
except ValueError as err:
    print('Fail-Closed 拦截原因:', err)
"
```

### 接入任意大模型或开源终端 Agent

```bash
# 方式 A：连接纯内网本地 vLLM / Ollama（零 API 成本，分子结构不出机房，超时绝不静默外传云端）
peppilot agent "编译 ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)，执行 3 步 MCTS 组合优化并给出 Fmoc-SPPS 固相合成路线" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# 方式 B：连接云端推理模型（DeepSeek 官方 / 火山引擎 Ark / OpenAI 兼容接口）
peppilot agent "在线检索 ChEMBL 中环孢素类似物的 Kd/IC50 活性测定记录，并逆向拆解其大环 SMILES 骨架" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# 方式 C：一键将 25 个 MCP 多肽工具与 25 个技能挂载到开源 OpenAI Codex CLI 或 Claude Code
peppilot mcp --install-codex
codex
```

---

## 为什么需要 PepPilot？

不同于把命令行工具简单包一层 Prompt 的轻量脚本，PepPilot 在大模型提案与最终分子交付之间建立了**三道可独立复核的科学防线**：

1. **可无损往返的非天然/套索/双环化学层（`src/peppilot/chemistry/notation.py`）**：
   - 支持首尾酰胺环、二硫键环、侧链内酰胺环、$N$-氯乙酰-半胱氨酸全环/内部 Cys 套索硫醚环（`clac-...@thioether(1,k)`）及 `TBMB / TATA / DBMB` 三臂交联双环肽的 **`BILN ↔ HELM v2` 双向确定性编译**。
   - **清晰披露单体覆盖边界**：内置 `322` 条 `pyPept` 单体表（`assets/pypept_monomers.csv`）支持目录检索与 `PepINVENT` CHUCKLES 掩码生成；原生 `BILN/HELM` 编译与 RDKit 全原子图/生理 pH 电荷核验完整覆盖 `20` 种天然 L/D 氨基酸、全套主链 $N$-甲基化变体（`meX` / `medX`）、`8` 种高频药化非天然单体（`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`）及 `4` 类共价成环/交联拓扑。
2. **程序执行、产物哈希与物理有效性的三层解耦（`src/peppilot/validators/` & `src/peppilot/jobs/`）**：
   - 受控作业独立报告 `execution_status`、`artifact_validation_status`（SHA-256 与路径沙箱）与 `scientific_validation_status`（`graph/1.0`、`conformer_geometry/1.0`、`complex_interface/1.0` 与强制去重复本 SHA-256 的 `md_stability/1.0`）。
3. **跨会话持久化的四层因果记忆与认识论回滚（`src/peppilot/infra/core/`）**：
   - 自动持久化防篡改 SHA-256 `journal.jsonl`、跨进程 `lineage.json` 谱系有向无环图、`causal_memory.json` 四层因果记忆（未记录倾向得分时诚实保持 `None`）以及 `epistemic_state.json`（幂等防重放的序贯 Tobit $e$-值假设检验与 **ATMS 污染实验轮次依赖回滚**）。

---

## 基准评测与闭环消融分析

我们在 [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 公开释放的 **2 道硫醚（`C–S–C`）大环肽设计任务**（`cp-core-o60885-p3--thioether` [BRD4 口袋] 与 `cp-core-p01584-p1--thioether` [IL-1$\beta$ 浅表蛋白互作界面]）上，使用 **AnewLabs 未修改的官方 `tests/runtime/scorer.py::measure` 离线静态评分器**（满分 `40.0` 分），对 **4 款可切换大模型底座**进行了四臂对照消融：

<p align="center">
  <img src="docs/assets/peppilot_ablation_chart.svg" alt="PepPilot 多模型与分靶点闭环消融结果" width="98%" />
</p>

| 可自由切换的底层 LLM 底座 | `Arm 1`: 质心直放<br/>*(无姿态优化)* | `Arm 2`: 单轮 +<br/>**相同 3D 摆姿态器** | `Arm 3`: Best-of-4 +<br/>**相同 3D 摆姿态器** *(4 次构建/题)* | **`Arm 4`: `PepPilot` 闭环智能体（/ 40）**<br/>*(BRD4 [构建数] · IL-1$\beta$ [构建数] · 接触恢复率)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(官方 API)* | `0.00` | `10.67` *(`13.33` / `8.00`)* | `10.67` *(`13.33` / `8.00`)* | **`18.00`** *(BRD4 **`20.00`** [30次] · IL-1$\beta$ **`16.00`** [40次, Cys7套索] · **45.0%**)* |
| **`GLM-5.4`** *(火山引擎 Ark)* | `0.00` | `10.33` *(`10.00` / `10.67`)* | `8.33` *(`16.67` / `0.00`)* | **`15.00`** *(BRD4 `16.67` [48次, Cys7套索] · IL-1$\beta$ `13.33` [32次] · **37.5%**)* |
| **`Kimi-K3.1-Pro`** *(火山引擎 Ark)* | `0.00` | `12.00` *(`13.33` / `10.67`)* | `10.33` *(`20.00` / `0.67`)* | **`13.00`** *(BRD4 **`20.00`** [25次] · IL-1$\beta$ `6.00`* [19次, `-10`碰撞] · **45.0%**)* |
| **`DeepSeek-V4.1-Flash`** *(火山 Ark)* | `0.00` | `14.33` *(`23.33` / `5.33`)* | `10.00` *(`16.67` / `3.33`)* | **`12.67`** *(BRD4 `16.67` [39次] · IL-1$\beta$ `8.67`* [42次, `-10`碰撞] · **44.2%**)* |
| **8 组（4 模型 × 2 靶点）等权均值** | **`0.00`** | **`11.83 / 40.0`** | **`9.83 / 40.0`** *(共 32 次构建)* | **`14.67 / 40.0`** *(共 275 次构建 · 较 Arm 3 **5胜3平0负**；较 Arm 2 **6胜2负**)* |

- **零依赖一键复算与全序列回归校验**：运行 `python examples/recompute_ablation_table.py` 即可从 [`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json) 离线复核全部均值、胜负关系与分靶点增益；`Arm 3` 与 `Arm 4` 的**全部 16 条入选 `clac-...@thioether(1,k)` 序列均已通过 `peppilot_compile_notation` 与 `HELM v2` 无损往返回归测试**。
- **关键科学发现与客观边界披露**：
  1. **闭环反馈在难靶点上的收益集中度**：在口袋规整的 BRD4（`O60885`）上，无反馈 `Best-of-4` 已达 `16.67`（`PepPilot`: `18.33`，`+1.67`）；而在单轮采样极易碰撞脱靶的 IL-1$\beta$ 浅表蛋白互作界面（`P01584`）上，`Best-of-4` 跌至 `3.00`，闭环缺失接触反馈将其提升至 `11.00`（`+8.00`，`4胜0平0负`，**贡献了 82.8% 的累计分数增益**）。
  2. **构建调用预算与语法空间说明**：由于单轮 Agent 可并行调用工具，`Arm 4` 在 8 轮内共执行 `275` 次三维构建（约为 `Arm 3` `32` 次的 `8.6` 倍），且提示中已给定允许 `D`-氨基酸与内部 `Cys` 套索环语法（截取各自前 4 次构建的本地代理均分为 `14.33` vs `12.00`）。**在严格相等的计算预算下检验历史反馈在更多未见靶点上的净增益**是我们下一阶段的首要实验课题。
  3. **与官方完整榜单（`>= 85 / 100` 通关线）的差距**：官方环肽赛道共 `10` 题，由 **40 分静态接触 + 60 分云端 `AnewMD` 10 ns 动力学稳定性**组成（`>= 85` 为 Pass，7 款主流模型中有 5 款通过率为 `0.0%`）。仅靠当前纯 CPU 刚体摆姿（最高 `20.00 / 40.0`），即便动态满分总分上界也为 `80 / 100`——这直接明确了 [`CONTRIBUTING.md`](CONTRIBUTING.md) **悬赏课题 #1（串联 GPU `Boltz-2` 柔性共折叠 + `OpenMM` 10 ns MD 精修）** 的攻关方向。

---

## 模块化多肽技能库与原子级引擎

PepPilot 内置 **25 个统一标准 `SKILL.md` 模块**（源码与 Wheel 安装均完整打包，诚实区分原生重引擎与协议适配器），配合 **14 个哈希锁定原子级引擎**与 **25 个 MCP `2025-11-25` 工具**：

### 1. Tier 1 — 10 个自研原生可执行多肽引擎（`skills/native/`）

| 原生技能 ID | 底层核心模块 | 本地实质执行的物理/化学/模型计算 |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) | 三臂 `TBMB/TATA/DBMB` 双环 AMBER RESP 力场封装（`MSU/TMB`）、口袋审计、`DiffDock/Vina` 与分段 `OpenMM` MD |
| **`crosslinked-peptide-structure`** | [`engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) | 共价交联 RDKit 权威拓扑 + `ETKDGv3` 三维构象系综、手性门控与 `Boltz-2 / GFN2-xTB` 精修阶段 |
| **`pocket-macrocycle-docking`** | [`design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) | 三维硫醚/内部 Cys 套索大环构建（`L/D`、`N-Me`、pH 7.4 电离）+ 128 姿态避碰旋转与 `ProLIF` 接触优化 |
| **`biln-helm-compiler`** | [`chemistry/notation.py`](src/peppilot/chemistry/notation.py) | `BILN ↔ HELM v2` 双向确定性编译（L/D、N-Me、NNAA、套索环、三臂双环）→ RDKit 拓扑、电荷与 bRo5 |
| **`four-stage-physics-validator`** | [`validators/suite.py`](src/peppilot/validators/suite.py) | 手性保持、共价键畸变、反式酰胺平面（$\omega$）、空间碰撞、口袋接触与复本哈希去重 MD 四阶段门控 |
| **`pareto-lead-optimization`** | [`design/generators.py`](src/peppilot/design/generators.py) | 交联锚点锁死保护的单体改构枚举 + 支持 `<`/`>` 删失标记的异方差 GP 排序 *(伪目标偏移与额外方差膨胀近似)* |
| **`esm2-local-scorer`** | [`esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) | 本地 GPU/CPU Meta `ESM-2` 伪对数似然（$\Delta\text{LL}$）零样本突变演化适应度打分 |
| **`peptide-biophysics-gate`** | [`peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) | 零依赖 CPU 净电荷、Eisenberg 两亲疏水矩、胰/糜蛋白酶切位点与溶血风险快筛 |
| **`cyclicpeptide-graph-analyzer`** | [`ecosystem.py`](src/peppilot/ecosystem.py) | 逆向环肽/分支肽 SMILES → 氨基酸边界、N-甲基化计数、CIP 手性中心与大环环尺寸图拆解 |
| **`public-peptide-db-retriever`** | [`datasets/hub.py`](src/peppilot/datasets/hub.py) | 带方法学防混用护栏的 `CycPeptMPDB`（`PEPPILOT_CYCPEPTMPDB_CSV`）、`DBAASP`（`PEPPILOT_DBAASP_DIR`）与在线 `ChEMBL` 检索 |

### 2. Tier 2（5 个开源生态协议适配器）与 Tier 3（10 个社区设计 SOP）

- **Tier 2 可执行协议适配器（`skills/adapters/`）**：`boltzgen-macrocycle-adapter`（RDKit 拓扑校验的 `BoltzGen` YAML）、`rosetta-bindcraft-adapter`（Rosetta `GenKIC` 闭环 XML 与 `BindCraft` 配置）、`pepinvent-chuckles-adapter`（322 种 `pyPept` 单体 CHUCKLES 掩码）、`spps-synthesis-rag-adapter`（Fmoc-SPPS 规则 + 980 条文献检索）及 `mcts-heuristic-explorer`（快速 UCT 启发式组合树预探索）。
- **Tier 3 社区精选设计 SOP（`skills/community/adaptyvbio/`）**：来自 [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (MIT) 的 10 套蛋白质/多肽设计标准规程（`protein-qc`、`binder-design`、`boltzgen`、`bindcraft`、`chai`、`ligandmpnn`、`proteinmpnn`、`rfdiffusion`、`ipsae`、`cell-free-expression`）。

<details>
<summary><b>点击展开：14 个哈希锁定原子级引擎、25 个 MCP 工具与 12 大公开多肽数据库防混用清单</b></summary>

#### A. 14 个源码哈希锁定原子级计算引擎（`peppilot catalog`）
- **拓扑与三维构象**：`build_crosslinked_peptide_topology` (RDKit)、`generate_rdkit_conformer_ensemble` (ETKDGv3)、`generate_boltz_conformer_ensemble` (Boltz-2)、`predict_cyclic_peptide_structure` (Boltz-2)。
- **半经验量化、聚类与透膜**：`optimize_conformer_ensemble_with_xtb` (GFN2-xTB ALPB)、`validate_cluster_select_conformers`、`export_structure_ensemble`、`predict_cyclic_peptide_permeability` (CPMP)。
- **受体、盲对接、RESP 力场与分段 MD**：`prepare_receptor`、`detect_pockets` (P2Rank)、`diffdock_screen` (DiffDock)、`parameterize_tbmb_scaffold` (AmberTools RESP `MSU/TMB`)、`relax_complexes` (OpenMM `ff14SB`)、`vina_refine` (AutoDock Vina) 及准入受控的 `tbmb_md_production`（3 复本分段哈希核验 NPT MD）。

#### B. 25 个 MCP `2025-11-25` 智能体工具（`peppilot-mcp`）
- **正向编译与逆向拆解**：`peppilot_compile_notation`, `peppilot_reverse_decompose_smiles`, `peppilot_score_developability`
- **公开多肽数据库总线**：`peppilot_list_public_dbs`（12 库防混用契约）, `peppilot_query_public_db`（实时在线检索 `chembl` $K_d/K_i/IC_{50}$ + 本地挂载 `cycpeptmpdb` 与 `dbaasp`；未挂载时严格返回 `status="unmounted"` 与 `0` 命中，绝不混入伪示例）
- **三维设计、多目标寻优与合成**：`peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_build_pocket_macrocycle`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch`, `peppilot_mcts_optimize`, `peppilot_synthesis_plan`, `peppilot_ecosystem_bridge`
- **物理门控、受控作业、技能与记忆**：`peppilot_validate_stage`, `peppilot_catalog_domain_tools`, `peppilot_job_profiles`, `peppilot_job_submit`, `peppilot_job_manage`, `peppilot_search_skills`, `peppilot_read_skill`, `peppilot_run_skill`, `peppilot_epistemic_claim`, `peppilot_causal_memory`, `peppilot_fork_audit`, `peppilot_backtrack_lineage`

#### C. 12 大公开多肽专库及防混用护栏（`peppilot dbs`）
涵盖 `CycPeptMPDB`（8,466 条透膜环肽，禁止被动 PAMPA 与外排 Caco-2 混池）、`DBAASP v3`（22,000+ 抗菌/溶血多肽，$\mu\text{g/mL}\to\mu\text{M}$ 精确分子量换算）、`GRAMPA`（51,345 条跨菌种 MIC）、`ChEMBL_Peptide`（在线 $K_d/K_i/IC_{50}$ 与 `<`/`>` 删失保留）、`PepBDB`、`Propedia v2.3`、`BioLiP2`（同源家族防泄漏切分 `peppilot.jobs.data.check_split`）、`BDB`（强制标注 `E4` 噬菌体富集读数，严禁混充 `E5` 平衡 $K_d$）、`CyclicPepedia`、`THPdb2`、`BIOPEP_UWM` 与 `RCSB_UniProt`。

</details>

---

## 5 分钟扩展新技能与参与开放共建

- **零侵入新增多肽技能**：在 `skills/native/` 或 `skills/adapters/` 下新建 `SKILL.md` + `scripts/run.py`（支持 `--describe` 与 JSON `stdin`），`PepPilotAgent` 与 Codex CLI 自动发现并在 `ProcessScope` 沙箱中生成 SHA-256 谱系回执。
- **扩展新型非天然单体或交联剂**：在 [`src/peppilot/chemistry/notation.py`](src/peppilot/chemistry/notation.py) 的 `NNAA_MONOMERS` 或 `CROSSLINK_COMPONENTS` 中添加 SMILES 模板即可打通编译、MCTS 搜索与 RDKit 拓扑门控。
- **认领开放研究悬赏（[`CONTRIBUTING.md`](CONTRIBUTING.md)）**：诚邀多肽计算与 AI4Science 研究者参与共建（实质贡献者可共同署名后续技术报告），重点方向包括 GPU `Boltz-2 + OpenMM` 柔性诱导契合、三维物理打分 MCTS、全碳订书肽 RESP 参数包及等预算多靶点评测基准。

## 开源协议与引用

本项目采用 **MIT License** 开源（见 [`LICENSE`](LICENSE)，第三方数据与组件溯源见 [`NOTICE`](NOTICE)），致谢 `Boehringer-Ingelheim/pyPept`、`dfwlab/cyclicpeptide`、`adaptyvbio/protein-design-skills`、`MolecularAI/PepINVENT`、`ndharms/peptide-agent`、`HannesStark/boltzgen`、`martinpacesa/BindCraft`、`MSDLLCpapers/PepThink-R1`、`houxuc-rgb/AgentPeptide` 及 `MacromNex` 等开源工作。如 PepPilot 对您的研究有帮助，欢迎引用 [`CITATION.cff`](CITATION.cff)。
