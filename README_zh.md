<div align="center">

# 🧬 PepPilot（多肽领航员）

**面向多肽、大环肽与交联双环肽发现的开源证据驱动科学智能体操作系统（双底座 × 全模型自由切换）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#快速上手)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-00A67E.svg)](#完整底层工具矩阵14-大原子级计算引擎--20-个-mcp-工具)
[![Agent Base](https://img.shields.io/badge/Agent底座-开源_Codex_CLI_%7C_原生_Python_Agent-FF6B35.svg)](#双引擎开源-agent-底座与-100-底层-llm-自由切换)
[![LLM Agnostic](https://img.shields.io/badge/底层模型-DeepSeek_%7C_Qwen本地vLLM_%7C_Claude_%7C_GPT-purple.svg)](#如何自由切换底层-llm零厂商锁定)
[![Tests](https://img.shields.io/badge/Tests-104%2B_Passed-brightgreen.svg)](#peppilot-bench-v10-实跑评测结果)

[**English (`README.md`)**](README.md) · [**智能体科学宪章 (`AGENTS.md`)**](AGENTS.md) · [**受控计算契约文档**](docs/peptide/README.md) · [**可复现容器规范**](containers/peppilot/Dockerfile) · [**Benchmark 实测 JSON**](benchmarks/results/peppilot_bench_v1_summary.json)

</div>

---

## 🌟 为什么需要 PepPilot？

目前市面上大多数生信/多肽 Agent 只是“用 Prompt 串联脚本”，把 **`exit_code == 0` 当成科学结论成立**——大模型裸写环肽 SMILES 极易翻转手性（$L \leftrightarrow D$）或写错成环位点、突变扫描会误伤双环肽交联锚点、把噬菌体展示丰度或对接打分等同于实验 $K_d$、且在遇到湿实验常见的 `<`/`>` 检测限删失（Censoring）数据时代理模型直接崩溃。

**PepPilot** (`peppilot`) 是一套**零商业绑定、物理化学与因果证据双把关的多肽发现操作系统**：
1. **双开源 Agent 运行时（100% 自由切换任意底层 LLM）**：既可作为 **开源 OpenAI Codex CLI**（Apache-2.0 本地终端 Agent 框架，绝非闭源商业黑盒）与 **Claude Code** 的原生 **MCP `2025-11-25` 内核**，也内置了**纯 Python 独立智能体 `PepPilotAgent`（`peppilot agent`）**，支持无缝切换 **DeepSeek-V3/V4/R1（官方或火山引擎 Ark）、本地 vLLM/SGLang/Ollama 部署的 Qwen3/Llama-3.3、Claude 或 GPT**。
2. **因果四层记忆与防篡改证据闭环内核**（提炼自 `BioMA-Infra`，100% 纯 Python 标准库）：内置 SHA-256 哈希链账本 `ScientificJournal`、有向无环谱系回溯 `LineageGraph`、**四层因果科学记忆**（`Working → Episodic → Semantic → Procedural`，带双重稳健 Catoni-AIPW 经验晋升门禁）、**Anytime-Valid Tobit 序贯 $e$-值假设检验**、污染实验轮次 **ATMS 自动依赖回滚**，以及**删失感知异方差 Tobit-EI 高斯过程**。
3. **原子级多肽、大环肽与双环肽物理化学计算体系**：内置确定性 **BILN ↔ HELM v2** 双向化学编译器（支持 D-构型氨基酸、主链 N-甲基化、8 种高频非天然氨基酸、首尾环肽、二硫键/内酰胺环及 **TBMB/TATA/DBMB 三臂交联双环肽**）、**BoltzGen** 靶点热点条件化生成协议、**14 个哈希锁定底层科学引擎**（`RDKit`、`Boltz-2`、`GFN-xTB`、`P2Rank`、`DiffDock`、`AMBER ff14SB/TLEaP + OpenMM`、`Vina`、`CPMP`）以及**四阶段确定性物理化学 Validator**。

---

## 🏗️ 双引擎开源 Agent 底座与 100% 底层 LLM 自由切换

```mermaid
flowchart TB
    subgraph L0["任意底层大模型（100% 自由切换 — 云端 API 或纯内网本地部署）"]
        LLM1["DeepSeek-V3 / V4 / R1<br/>(官方 API 或火山引擎 Ark)"]
        LLM2["本地 vLLM / SGLang / Ollama<br/>(Qwen3, Llama-3.3, DeepSeek-Distill)"]
        LLM3["OpenAI GPT / Anthropic Claude<br/>(直连或 OpenRouter)"]
    end

    subgraph L1["双开源 Agent 运行时底座（任选其一，共享同一套工具与技能）"]
        R1["底座 A：开源 Codex CLI (`openai/codex`)<br/>自动加载 `AGENTS.md` + MCP 2025-11-25 stdio 协议"]
        R2["底座 B：内置纯 Python `PepPilotAgent`<br/>`peppilot agent '...'` + `ResilientLLMClient` 自动故障转移"]
    end

    subgraph L2["PepPilot 科学操作系统内核 (`peppilot-mcp` — 20 个工具 & 19 个多肽技能)"]
        K1["BILN ↔ HELM 确定性编译器<br/>L/D · N-Me · NNAA · TBMB 双环肽"]
        K2["12 大公开多肽专库联邦检索<br/>CycPeptMPDB · DBAASP · ChEMBL"]
        K3["BoltzGen 靶点条件生成 +<br/>Tobit-GP 删失感知多目标优化"]
        K4["四层因果记忆 +<br/>ATMS 污染回滚 & SHA-256 谱系图"]
    end

    subgraph L3["两级零信任受控作业与四阶段物理化学独立门控"]
        B["两级受控 Broker (`exploratory_template` 动态槽位 vs `production_qualified` 生产准入)"]
        T["14 大底层计算引擎：RDKit · Boltz-2 · GFN-xTB · P2Rank · DiffDock · AMBER/TLEaP · OpenMM · Vina · CPMP · ESM-2"]
        V["四阶段科学 Validator：`graph/1.0` · `conformer_geometry/1.0` · `complex_interface/1.0` · `md_stability/1.0`"]
    end

    L0 --> L1 --> L2 --> B --> T --> V --> K4
```

### 如何自由切换底层 LLM（零厂商锁定）

- **方式一：纯 Python 内置智能体（无需安装任何外部二进制，开箱即用）**
  ```bash
  # 1. 连接纯内网本地 vLLM / Ollama（如 Qwen3-32B，零云端费用、数据不出机房）
  peppilot agent "编译 cyclo(G-dA-meL-V-P-Aib-F)，评估透膜性与酶切风险，并给出 6 个改造候选" \
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

  # 2. 连接 DeepSeek 官方或火山引擎 Ark
  peppilot agent "在 CycPeptMPDB 中检索 PAMPA > -5.0 的 N-甲基化六元环肽构效规律" \
    --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY
  ```
- **方式二：开源 Codex CLI 终端底座（`codex` + `peppilot-mcp`）**
  在 `~/.codex/config.toml` 中配置任意 OpenAI 兼容 `base_url` 与模型名，执行 `peppilot mcp --install-codex` 后运行 `codex` 即可。

---

## 🛠️ 完整底层工具矩阵：14 大原子级计算引擎 + 20 个 MCP 工具

PepPilot 在合约层严格隔离 **`execution_status`（程序退出码 0） ≠ `artifact_validation_status`（SHA-256 制品完整） ≠ `scientific_validation_status`（独立物理化学校验通过）**。

### A. 14 个源码哈希锁定的多肽底层物理化学工具（`peppilot catalog`）

| 计算阶段 | 工具名称 | 底层科学引擎 | 核心物理化学契约与输出 |
| :--- | :--- | :--- | :--- |
| **1. 共价交联拓扑** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | 权威原子图、末端封端（`Ac`/`NH2`）、pH 微态电荷（含 `+1` 硫鎓锚点）、手性与 `TBMB`/`TATA`/二硫键交联图 |
| **2a. 距离几何构象** | `generate_rdkit_conformer_ensemble` | **RDKit ETKDGv3** | 大环距离几何 3D 构象采样（如 16 肽 $K=10$ 自动派生 ~200 初始构象） |
| **2b. 深度扩散构象** | `generate_boltz_conformer_ensemble` | **Boltz-2** | 扩散模型提供 3D 坐标提案，强制投影回 RDKit 权威拓扑图 |
| **2c. 环肽复合物折叠** | `predict_cyclic_peptide_structure` | **Boltz-2** (`cyclic: true`) | 首尾环肽单体或受体-环肽复合物 mmCIF 结构预测 |
| **3a. 半经验量子化学** | `optimize_conformer_ensemble_with_xtb` | **GFN2-xTB** (`ALPB`) | 两阶段（`normal` → `tight`）隐式溶剂量子力学几何优化，支持中断续跑 |
| **3b. 几何聚类筛选** | `validate_cluster_select_conformers` | **RDKit + RMSD** | 重原子 RMSD 去重、键长/碰撞几何门控与最远点多样性采样 |
| **3c. 系综标准化导出** | `export_structure_ensemble` | **PepPilot Exporter** | 导出最终 $K$ 个聚类代表结构的 PDB、SDF、能量表与哈希清单 |
| **4a. 受体结构准备** | `prepare_receptor` | **BioPython / PDBFixer** | 按策略保留聚合物链/显式辅因子，输出缺失残基修补审计与 AMBER 输入 |
| **4b. 结合口袋假设** | `detect_pockets` | **P2Rank** | 蛋白表面可成药/多肽识别口袋质心与评分假设 |
| **5. 全局盲对接筛查** | `diffdock_screen` | **DiffDock** | 全局扩散对接并归属最近 P2Rank 口袋，执行松弛前化学拓扑过滤 |
| **6a. 交联骨架参数封包** | `parameterize_tbmb_scaffold` | **AmberTools (`tleap`)** | 校验经审核的多构象 RESP 电荷（`MSU/NMU/CMU/TMB`）与 `frcmod`，禁止 AM1-BCC 凑数 |
| **6b. 受限全原子松弛** | `relax_complexes` | **AMBER ff14SB + OpenMM** | 逐序列 `tleap` 组装（显式构建 3 条 `SD-CM` 共价键）+ OpenMM 受限能量/力松弛 |
| **7. 局部精确复评分** | `vina_refine` | **AutoDock Vina + Meeko** | 对松弛复合物执行 `--score_only` 与包围盒 `--local_only` 局部精修打分 |
| **8. 环肽透膜性预测** | `predict_cyclic_peptide_permeability` | **CPMP** | 环肽 SMILES 的 PAMPA、Caco-2、RRCK、MDCK 跨膜渗透性预测 |

*(此外还包含 `tools/our_tools/tbmb_md_{stage_a,build,minimize,equilibrate,production}.py` 三复本 1 ns 分段哈希校验可重启 OpenMM NPT 生产级分子动力学模块，受 `production_gate` 独立准入门禁保护)。*

---

## 🧩 多肽专属技能库与来源谱系（19 个精选模块，零历史噪音）

`skills/` 目录已彻底剔除非多肽领域的冗余文件，保留 **19 个高纯度多肽与结构生物学技能**。其中 **7 个核心技能采用 *"Light-Prompt, Heavy-CLI"* 自包含可执行标准**（`SKILL.md` + `scripts/*.py`，100% 通过 `--describe` 契约校验，可在 `ProcessScope` 沙箱中独立运行并生成 SHA-256 谱系回执，也可直接拷贝到 Claude Code / Cursor / OpenHands 中即插即用）：

| 技能 ID (`skill_id`) | 形态分类 | 来源与学术/工业借鉴谱系 | 核心功能说明 |
| :--- | :--- | :--- | :--- |
| **`biln-helm-compiler`** | ⚡ **Heavy-CLI 可执行** | **PepPilot 原生** *(融合勃林格殷格翰 `pyPept` BILN 与 Pistoia `HELM v2` 规范)* | BILN ↔ HELM 双向编译，支持 L/D、N-甲基化、8 种 NNAA、大环与 TBMB 双环肽 → RDKit 权威拓扑与 bRo5 成药性 |
| **`de-novo-macrocycle-design`** | ⚡ **Heavy-CLI 可执行** | **PepPilot 原生** *(集成 MIT `BoltzGen` 协议 + BioMA 权威拓扑投影)* | 靶点热点条件化的首尾环肽/二硫键肽/TBMB 双环肽从头生成规范与 RDKit 化学图投影 |
| **`pareto-lead-optimization`** | ⚡ **Heavy-CLI 可执行** | **PepPilot × BioMA-Infra** *(吸收默沙东 `PepThink-R1`、阿斯利康 `PepINVENT` 与 CMU `Pepti-Agent` 思想)* | 交联锚点锁定的 N-甲基化、D-氨基酸抗酶切改造、NNAA 替换 + 异方差 Tobit-EI GP 多目标批次推荐 |
| **`four-stage-physics-validator`** | ⚡ **Heavy-CLI 可执行** | **PepPilot × BioMA-Peptide** *(结合 Adaptyv Bio 结构质量控制指标)* | `graph/1.0`、`conformer_geometry/1.0`、`complex_interface/1.0`、`md_stability/1.0` 四阶段确定性物理门控 |
| **`public-peptide-db-retriever`** | ⚡ **Heavy-CLI 可执行** | **PepPilot × OpenPepAtlas** *(12 大公开多肽数据库语义与证据分级注册表)* | 跨 `CycPeptMPDB`（8,466 条实测大环肽）、`DBAASP v3` 与 `ChEMBL` 的离线/在线构效检索与单位防混入保护 |
| **`peptide-biophysics-gate`** | ⚡ **Heavy-CLI 可执行** | **BioMA-Infra 核心迁移** *(零依赖本地 CPU 生物物理预筛门禁)* | 净电荷、Eisenberg 螺旋疏水矩、Boman 指数、胰蛋白酶/糜蛋白酶切割位点与溶血风险快速过滤 |
| **`esm2-local-scorer`** | ⚡ **Heavy-CLI 可执行** | **BioMA-Infra 核心迁移** *(Meta `ESM-2` 本地 GPU/CPU 语言模型适配器)* | 多肽天然残基位点进化伪对数似然（PLL）零样本突变打分，支持繁忙 GPU 自动回退 |
| **`crosslinked-peptide-structure`** | 📋 **领域 SOP 技能** | **BioMA-Peptide 核心原创** *(含化学 Schema、停止规则与阶段制品合同)* | 9 步双路径（RDKit + Boltz → GFN-xTB 两阶段优化 → RMSD 聚类）交联肽 3D 系综生成规范 |
| **`tbmb-bicyclic-peptide-docking`** | 📋 **领域 SOP 技能** | **BioMA-Peptide 核心原创** *(TBMB 双环肽受体对接与全原子松弛规范)* | RESP 参数封包、受体清理、P2Rank、DiffDock、AMBER/OpenMM 受限松弛与 Vina 局部复评分 |
| *+ 9 个结构与序列支撑 SOP* | 📋 **领域 SOP 技能** | **BioMA-Peptide 核心原创** | `cyclic-peptide-structure`, `cyclic-peptide-permeability`, `target-structure-retrieval`, `binding-pocket-detection`, `protein-structure-reasoning`, `protein-sequence-engineering`, `protein-developability-screening` 等 |

---

## 🗄️ 12 大公开多肽数据库与证据防踩坑护栏（Datasets Hub）

通过 `peppilot dbs` 或 `peppilot_query_public_db`，PepPilot 统一对齐了 **12 个公开多肽与大环肽权威数据源**，并内置**认识论证据等级（`E1` 代理预测 → `E4` 筛选富集 → `E5` 定量湿实验）**与**跨实验防混用护栏**：

| 数据库名称 | 数据规模与覆盖模态 | 编码格式 | 核心测量终点 | 内置认识论与实验单位防踩坑护栏（Pitfall Guard） |
| :--- | :--- | :--- | :--- | :--- |
| **`CycPeptMPDB`** *(支持本地全库 + 内置金标集)* | **8,466** 条 N-甲基化/首尾环/酯肽大环 | `HELM` + 等构 `SMILES` | `PAMPA`, `Caco-2`, `MDCK`, `RRCK` ($\log P_e$) | 严禁将被动扩散 `PAMPA` 与受外排转运体影响的 `Caco-2`/`MDCK` 未经分层直接合并建模 |
| **`DBAASP v3`** *(支持本地镜像 + 内置参考)* | **22,000+** 线性/环状/D-构型/二硫键抗菌肽 | 修饰 `FASTA` + 链内成环键 | `MIC`, `MBC`, `HC50`（溶血毒性） | $\mu\text{g/mL}$ 必须按精确分子量换算为 $\mu\text{M}$ 后方可跨分子量比活性；细胞 MIC $\neq$ 靶点结合 $K_d$ |
| **`GRAMPA`** | **51,345** 条多物种细菌抗菌活性对 | `FASTA` | $\log_{10}(\text{MIC }\mu\text{M})$ | 通过因果 CATE 作用域门控拦截跨库（`APD` vs `DBAASP`）批次混杂与跨菌种负迁移 |
| **`ChEMBL_Peptide`** *(在线 REST)* | **45,000+** 治疗性多肽与大环构效记录 | `HELM` + `SMILES` | $K_d$, $K_i$, $IC_{50}$, $EC_{50}$ | 强制将 $K_d/K_i/IC_{50}/\%$抑制率分流至独立 `measurement_kind`，无损保留 `<` 与 `>` 删失标记 |
| **`PepBDB` / `Propedia v2.3` / `BioLiP2`** | **13,000–40,000+** 蛋白-多肽 3D 复合物 | `mmCIF` / `PDB` + 界面聚类 | 3D 接触残基、埋藏面积 $\Delta\text{SASA}$ | 强制按同源/家族/聚类组执行 `check_split`，杜绝训练集-测试集序列泄漏 |
| **`BDB`（噬菌体/mRNA 展示库）** | **3,200+** 淘选实验集（含 `C..C` 与 `3-Met` 双环库） | 模板 `FASTA` + NGS 读数 | 淘选富集度 / NGS 丰度 | 严格标记为 **`E4` 定性富集证据**——测序丰度受扩增偏倚影响，绝不等同于平衡解离常数 $K_d$（`E5`） |
| **`CyclicPepedia` / `THPdb2` / `BIOPEP` / `RCSB_UniProt`** | **1.2k–220k+** 临床成药多肽与实验晶体库 | `HELM` / `mmCIF` / Swiss-Prot | 半衰期、给药途径、受体缺失区 | `feature_validation.py` 强制保留 Swiss-Prot 模糊序列边界（`?`, `<`, `>`），禁止模型臆造精确截断位点 |

---

## 📊 `PepPilot-Bench v1.0` 实跑评测结果

只需一行命令 `peppilot bench --out-json benchmarks/results/peppilot_bench_v1_summary.json` 即可在 ~10 秒内完全离线复现（已在远端 Python `3.11.16` + RDKit `2026.03.1` + **`CycPeptMPDB` 500 条真实湿实验大环肽数据**上实跑验证）：

### 赛道 B1 · 多拓扑 BILN ↔ HELM 化学编译与价态陷阱基准（`24` 个复杂体系）
- **20 种合法多肽/大环/双环拓扑 RDKit 原子图与形式电荷校验通过率**：**`20 / 20 (100.0%)`**（覆盖线性封端肽、首尾环肽、二硫键环肽、内酰胺桥环肽、`DBMB` 单环肽、`TBMB`/`TATA` 三臂交联双环肽，含 pH `5.0–7.4` 组氨酸/硫鎓微态电荷切换、D-氨基酸、N-甲基化及 8 种 NNAA）。
- **BILN ↔ HELM v2 双向往返 `chemical_hash` 与等构手性 SMILES 不变性**：**`20 / 20 (100.0%)`**。
- **非法化学价态与拓扑陷阱拦截率**：**`4 / 4 (100.0%)`**（精准拦截脯氨酸/羟脯氨酸 N-甲基化超价错误、带封端首尾成环冲突、以及非 Met/Cys 位点 TBMB 交联错误）。

### 赛道 B2 · 四阶段确定性物理化学 Validator 对抗拦截基准（`10` 组正负对照）
- **`graph/1.0`、`conformer_geometry/1.0`、`complex_interface/1.0`、`md_stability/1.0` 综合准确率**：**`10 / 10 (100.0%)`**（**假阳性率 `0.0%`**，**假阴性率 `0.0%`**）——100% 拦截单残基 $L \to D$ 手性翻转、电荷不符、共价键拉伸畸变、链间原子严重碰撞（`<1.95 Å`）、口袋质心漂移及 3 复本 MD 配体解离轨迹。

### 赛道 B3 · 真实湿实验 `CycPeptMPDB` 检测限删失（Censored）多轮闭环透膜性优化
*实验设置：基于 `CycPeptMPDB` 500 条真实大环肽湿实验数据，`10` 个随机种子 × `4` 轮 DBTL × 每轮挑选 `6` 条大环肽（从低透膜初筛苗头出发），包含真实的 **30% 检测下限左删失观测**（$\log P_e \le -4.92$），目标为发现 Top-10% 高透膜可口服潜力大环肽（$\log P_e \ge -4.36$）。*

| 闭环采集策略 | 平均发现 Top-10% 高透膜大环肽命中数 | 相对命中收益 | 平均最佳实测 PAMPA ($\log P_e$) |
| :--- | :---: | :---: | :---: |
| `Naive Drop-Censored GP` *(直接丢弃 `< LOD` 删失孔 — 幸存者偏差)* | `1.00` | `0.43×` *(严重退化)* | `-4.451` |
| `Random Search` *(均匀随机基线)* | `2.30` | `1.00×` | `-4.254` |
| **`PepPilot Heteroscedastic Tobit-EI GP`** *(删失感知)* | **`4.10`** | **`1.78×` vs 随机 / `4.10×` vs 朴素 GP** | **`-4.265`** |

### 赛道 B4 · 认识论防自嗨回声、ATMS 污染回滚与双环锚点安全性
- **LLM 自引用回声阻断率**：**`100.0%`**（自动判定 `CIRCULAR_NO_WEIGHT`, $e=1.0$，杜绝大模型靠文字复述给自己加科学置信度）；
- **ATMS 污染实验轮次自动回滚**：**`100.0%`** 隔离受污染证据包并将受影响假设鞅精确重置为 `1.000`；
- **TBMB 双环肽 80 次自动化药化改造锚点错乱率**：**`0 / 80 (0.0%)`**。

---

## 🔌 极速可扩展性：5 分钟扩展新化学单体、新技能或新预测器

1. **零代码侵入挂载新 `SKILL.md`（`skills/peppilot/<your-skill>/`）**：
   新建含 `SKILL.md` + `scripts/run.py`（支持 `--describe` 与 JSON `stdin`）的目录，`PepPilot` 即自动在 `peppilot_search_skills` 与 `peppilot_run_skill` 中发现并在 `ProcessScope` 沙箱内执行，自动记录 SHA-256 账本与谱系图。
2. **一行配置扩展新型非天然氨基酸与多臂交联剂（`src/peppilot/chemistry/notation.py`）**：
   在 `NNAA_MONOMERS` 或 `CROSSLINK_COMPONENTS` 字典中添加单体/交联剂 SMILES 模板，即可自动打通 BILN/HELM 编译、RDKit 校验与多目标药化改造算子。
3. **热插拔外部深度学习预测器/生成器（`SubprocessWorldModelAdapter`）**：
   通过标准 JSON-stdio 协议接入任意外部 conda 环境或容器中的大模型（如 `Chai-1`、`LigandMPNN`、`ESM-3`、自研 QSAR 模型），无需污染主包依赖。
4. **自定义阶段物理校验器（`src/peppilot/validators/suite.py`）**：
   在 `VALIDATOR_REGISTRY` 注册确定性校验函数即可在任意受控作业 Profile 中启用强制准入审核。

---

## 🚀 快速上手

```bash
# 1. 安装并全面自检（14 大底层工具、19 个多肽技能、12 大公开库与外部引擎）
pip install -e ".[peptide,dev]"
peppilot doctor

# 2. 编译 TBMB 交联双环肽并执行 bRo5 透膜性 / 蛋白酶切风险预评估
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability

# 3. 检索 CycPeptMPDB 真实高透膜大环肽湿实验构效数据
peppilot dbs --query-db cycpeptmpdb --assay PAMPA --min-log-pe -5.0 --limit 5

# 4. 方式 A：一键接入开源 Codex CLI 终端底座
peppilot mcp --install-codex
codex

# 5. 方式 B：直接运行纯 Python PepPilotAgent（支持任意本地 vLLM / DeepSeek / OpenAI 接口）
peppilot agent "分析 TBMB 双环肽 ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8) 的酶切弱点并推荐 5 个抗降解修饰候选" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# 6. 复现 PepPilot-Bench v1.0 四大赛道并运行全套单元测试
peppilot bench
pytest tests/peptide -q
```

## 📄 开源协议

本项目基于 **MIT License** 开源发布。
