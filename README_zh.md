<div align="center">

# 🧬 PepPilot（多肽领航员）

**面向多肽、大环肽与交联双环肽发现的开源证据驱动科学智能体操作系统（双开源底座 × 全模型自由切换 × 11 大开源生态融合）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#快速上手)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25_24_Tools-00A67E.svg)](#完整底层工具矩阵14-大原子级计算引擎--24-个-mcp-工具)
[![Agent Base](https://img.shields.io/badge/Agent底座-开源_Codex_CLI_%7C_原生_Python_Agent-FF6B35.svg)](#双引擎开源-agent-底座与-100-底层-llm-自由切换)
[![LLM Agnostic](https://img.shields.io/badge/底层模型-DeepSeek_%7C_Qwen本地vLLM_%7C_Claude_%7C_GPT-purple.svg)](#如何自由切换底层-llm零厂商锁定)
[![Skills](https://img.shields.io/badge/多肽技能库-33_个精选模块_(12_个_Heavy--CLI)-9B59B6.svg)](#开源多肽生态与技能库全谱系33-个模块及明确来源)

[**English (`README.md`)**](README.md) · [**智能体科学宪章 (`AGENTS.md`)**](AGENTS.md) · [**受控计算契约文档**](docs/peptide/README.md) · [**可复现容器规范**](containers/peppilot/Dockerfile)

</div>

---

## 🌟 为什么选择 PepPilot？

多数生信/多肽大模型智能体只是“用 Prompt 串联脚本”，把 **`exit_code == 0` 等同于科学结论成立**——裸写环肽 SMILES 极易翻转 $L/D$ 手性中心、突变扫描会误伤双环肽交联锚点、把噬菌体展示丰度或对接打分混同于平衡解离常数 $K_d$、且在遇到湿实验 `<`/`>` 检测限删失（Censoring）或固相合成（SPPS）困难序列时束手无策。

**PepPilot** (`peppilot`) 是一套**零商业绑定、集齐开源社区 11 大顶尖多肽/蛋白工具生态、并以物理化学独立校验和因果记忆兜底的多肽发现操作系统**：

1. **双开源 Agent 运行时（100% 自由切换任意底层 LLM）**：
   - 既可作为 **开源 OpenAI Codex CLI**（Apache-2.0 本地终端 Agent 框架，绝非闭源商业黑盒）与 **Claude Code** 的原生 **MCP `2025-11-25` 内核**；
   - 也内置**纯 Python 独立智能体 `PepPilotAgent`（`peppilot agent "..."`）**，支持一行命令直连 **DeepSeek-V3/V4/R1（官方或火山引擎 Ark）、纯内网 vLLM/SGLang/Ollama 部署的 Qwen3/Llama-3.3、Claude 或 GPT**。
2. **因果四层记忆与防篡改证据闭环内核**（提炼自 `BioMA-Infra`，100% 纯 Python 标准库）：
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

```mermaid
flowchart TB
    subgraph L0["任意底层大模型（100% 自由切换 — 云端 API 或纯内网本地 vLLM/Ollama）"]
        LLM1["DeepSeek-V3 / V4 / R1<br/>(官方 API 或火山引擎 Ark)"]
        LLM2["本地 vLLM / SGLang / Ollama<br/>(Qwen3, Llama-3.3, DeepSeek-Distill)"]
        LLM3["OpenAI GPT / Anthropic Claude<br/>(直连或 OpenRouter)"]
    end

    subgraph L1["双开源 Agent 运行时底座（任选其一，共享全套 24 个工具与 33 个技能）"]
        R1["底座 A：开源 Codex CLI (`openai/codex`)<br/>自动加载 `AGENTS.md` + MCP 2025-11-25 stdio (`peppilot-mcp`)"]
        R2["底座 B：内置纯 Python `PepPilotAgent`<br/>`peppilot agent '...'` + `ResilientLLMClient` 故障自动转移"]
    end

    subgraph L2["PepPilot 科学操作系统内核 (24 个 MCP 工具 · 33 个多肽技能 · 12 大公开多肽专库)"]
        K1["正向 BILN/HELM (322 种 pyPept 单体)<br/>+ 逆向 `cyclicpeptide` 环肽图拆解"]
        K2["从头设计：BoltzGen · BindCraft · Rosetta GenKIC<br/>+ AdaptyvBio RFdiffusion/LigandMPNN/Chai"]
        K3["先导优化：Tobit-EI GP · 多步 MCTS 树搜索<br/>· PepINVENT CHUCKLES · SPPS 固相合成 RAG"]
        K4["四层因果记忆 · Tobit 序贯 e-值<br/>· ATMS 污染回滚 · SHA-256 谱系回溯"]
    end

    subgraph L3["两级零信任受控作业与四阶段物理化学独立门控"]
        B["两级受控 Broker (`exploratory_template` 动态槽位 vs `production_qualified` 生产准入)"]
        T["14 大底层计算引擎：RDKit · Boltz-2 · GFN2-xTB · P2Rank · DiffDock · AMBER/TLEaP · OpenMM · Vina · CPMP · ESM-2"]
        V["四阶段科学 Validator：`graph/1.0` · `conformer_geometry/1.0` · `complex_interface/1.0` · `md_stability/1.0`"]
    end

    L0 --> L1 --> L2 --> B --> T --> V --> K4
```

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

## 🧩 开源多肽生态与技能库全谱系（33 个模块及明确来源）

PepPilot 将社区 **11 个代表性开源多肽/蛋白工程项目**的核心资产与协议深度整合进 `skills/`。其中 **12 个核心技能采用自包含可插拔的 *"Light-Prompt, Heavy-CLI"* 标准**（`SKILL.md` + `scripts/*.py`，100% 支持 `--describe` 契约自省、`ProcessScope` 沙箱隔离与 SHA-256 账本回执，也可直接拷贝到 Claude Code / Cursor / OpenHands 中独立运行）：

### A. 12 个自包含可执行 *"Light-Prompt, Heavy-CLI"* 多肽技能（`skills/peppilot/`）

| 技能 ID (`skill_id`) | 集成的开源社区来源与许可证 | 核心能力说明 |
| :--- | :--- | :--- |
| **`biln-helm-compiler`** | **PepPilot × 勃林格殷格翰 [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept)** *(MIT，含 322 种官方单体表)* | BILN ↔ HELM v2 双向确定性编译，支持 L/D、N-甲基化、NNAA、大环与 TBMB/TATA/DBMB 双环肽 → RDKit 权威拓扑与 bRo5 成药性 |
| **`cyclicpeptide-graph-analyzer`** | **DFW Lab [`dfwlab/cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide)** *(MIT)* | **逆向结构→序列拆解**：输入任意未知环肽/修饰肽 SMILES，自动解析氨基酸残基数、N-甲基化位点、CIP 手性中心与大环尺寸 |
| **`mcts-macrocycle-optimizer`** | **MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp)** *(MIT)* | **多步蒙特卡洛树搜索（MCTS-UCT）**：在锁死交联锚点前提下，执行 2–4 步组合 N-甲基化 + D-氨基酸 + NNAA 协同优化，突破单点突变局限 |
| **`peptide-synthesis-rag`** | **MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent)** *(MIT，含 980 条文献合成数据集)* | **固相合成（Fmoc-SPPS）与自组装路线顾问**：困难缩合位点（N-Me/Aib/疏水聚集）诊断、切割鸡尾酒配方、高稀释大环化/TBMB 交联方案 + 相似文献实验条件 RAG |
| **`pepinvent-chuckles-bridge`** | **阿斯利康 [`MolecularAI/PepINVENT`](https://github.com/MolecularAI/PepINVENT)** *(Apache-2.0)* | 检索 322 种 `pyPept` 非天然单体并将待优化位点（`?`）编译为 `PepINVENT` **CHUCKLES** 原子级掩码字符串与 RL 多参数优化配置 |
| **`rosetta-bindcraft-protocols`** | **MacromNex [`rosetta_kic_mcp`](https://github.com/MacromNex/rosetta_kic_mcp) & [`bindcraft_mcp`](https://github.com/MacromNex/bindcraft_mcp)** | 生成标准 RosettaScripts GenKIC / `PeptideCyclizeMover` 环肽闭合精修 XML 与 `BindCraft` 短肽/环肽 Binder 设计配置 |
| **`de-novo-macrocycle-design`** | **MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) × PepPilot** *(MIT)* | 靶点结合热点条件化的环肽/二硫键肽/TBMB 双环肽 `BoltzGen` 扩散生成 YAML 与 RDKit 权威拓扑投影 |
| **`pareto-lead-optimization`** | **默沙东 [`PepThink-R1`](https://github.com/MSDLLCpapers/PepThink-R1) & CMU [`Pepti-Agent`](https://github.com/houxuc-rgb/AgentPeptide) × BioMA-Infra** | 锚点保护的单体级药化改造 + 支持 `<`/`>` 删失实验数据的异方差 Tobit-EI 高斯过程多目标批次推荐 |
| **`four-stage-physics-validator`** | **PepPilot × BioMA-Peptide** | `graph/1.0`、`conformer_geometry/1.0`、`complex_interface/1.0`、`md_stability/1.0` 四阶段确定性物理化学门控 |
| **`public-peptide-db-retriever`** | **PepPilot × OpenPepAtlas** | 跨 12 大公开多肽数据库（`CycPeptMPDB` 8,466 条实测环肽、`DBAASP v3`、`ChEMBL`）的构效检索与单位防混入保护 |
| **`peptide-biophysics-gate` & `esm2-local-scorer`** | **BioMA-Infra × Meta `ESM-2`** *(Apache-2.0)* | 本地 CPU 电荷/螺旋疏水矩/蛋白酶切/溶血预筛门禁 + 本地 GPU/CPU `ESM-2` 伪对数似然（$\Delta\text{LL}$）突变零样本打分 |

### B. 21 个精选结构与多肽设计工作流 SOP（`skills/community/adaptyvbio/` & `skills/*/our-skills/`）

- **10 个来自 Adaptyv Bio [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (MIT) 的官方设计技能**：
  `protein-qc`（ipTM / pAE / 形状互补性 / 疏水聚集结构 QC）、`binder-design`、`boltzgen`、`bindcraft`、`chai`（Chai-1 复合物折叠）、`ligandmpnn`（感知非蛋白交联核心/小分子的逆折叠）、`proteinmpnn`、`rfdiffusion`、`ipsae`（界面 pSAE 打分）、`cell-free-expression`（无细胞表达评估）。
- **11 个来自 `BioMA-Peptide` 原创验证的干实验 SOP 技能**：
  `crosslinked-peptide-structure`（9 步 RDKit + Boltz + GFN2-xTB 交联肽 3D 系综 SOP）、`tbmb-bicyclic-peptide-docking`（RESP 骨架封包 + P2Rank + DiffDock + AMBER/OpenMM 松弛 + Vina 复评分 SOP）、`cyclic-peptide-structure`、`cyclic-peptide-permeability`、`target-structure-retrieval`、`binding-pocket-detection` 等。

---

## 🛠️ 完整底层工具矩阵：14 大原子级计算引擎 + 24 个 MCP 工具

### A. 14 个源码哈希锁定的原子级多肽计算引擎（`peppilot catalog`）

| 计算阶段 | 工具名称 | 底层科学引擎 | 强制执行的物理化学契约 |
| :--- | :--- | :--- | :--- |
| **1. 共价交联拓扑** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | 权威原子图、封端（`Ac`/`NH2`）、pH 微态电荷（含 `+1` 硫鎓锚点）、手性与 `TBMB`/`TATA`/二硫键交联图 |
| **2. 构象与复合物采样** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit ETKDGv3**<br/>**Boltz-2** | 大环距离几何采样 + Boltz-2 扩散 3D 坐标提案，严格投影回 RDKit 权威拓扑图 |
| **3. 半经验量子化学与聚类** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | 两阶段（`normal` → `tight`）隐式溶剂 QM 几何优化、断点续跑与重原子 RMSD 最远点聚类 |
| **4–5. 受体、口袋与盲对接** | `prepare_receptor` · `detect_pockets` · `diffdock_screen` | **BioPython** · **P2Rank** · **DiffDock** | 链/显式辅因子保留审计、P2Rank 口袋质心假设与全局扩散对接 |
| **6–7. RESP 力场松弛与复评分** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` · `vina_refine` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** · **Vina** | 经审核多构象 RESP 参数包（`MSU/NMU/CMU/TMB`）、显式连接 `SD-CM` 共价键、OpenMM 受限松弛与局部 Vina 精修 |
| **8. 透膜性与分段生产 MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(独立准入门控)* | **CPMP**<br/>**OpenMM CUDA/CPU** | PAMPA/Caco-2/MDCK/RRCK 透膜预测 + 3 复本 1 ns 分段哈希校验可重启 NPT 分子动力学 |

### B. 24 个 MCP `2025-11-25` 智能体工具（`peppilot-mcp`）

| 能力域 | MCP 工具名称（`peppilot_*`） |
| :--- | :--- |
| **正向编译与逆向环肽图拆解** | `peppilot_compile_notation`, `peppilot_reverse_decompose_smiles`, `peppilot_score_developability` |
| **12 大公开多肽专库检索** | `peppilot_list_public_dbs`, `peppilot_query_public_db` |
| **从头设计、GP、MCTS 与固相合成** | `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch`, `peppilot_mcts_optimize`, `peppilot_synthesis_plan`, `peppilot_ecosystem_bridge` |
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

---

## 🔌 极速可扩展性：5 分钟扩展新单体、新技能或外部 GPU 大模型

1. **零代码侵入添加 Heavy-CLI 新技能（`skills/peppilot/<your-skill>/`）**：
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
# 1. 安装并全面自检（14 大底层工具、32 个多肽技能、12 大公开库与外部引擎）
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install -e ".[peptide,dev]"
peppilot doctor

# 2. 正向编译 TBMB 双环肽 & 逆向拆解未知大环肽 SMILES
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability
peppilot decompose "CC(=O)N[C@@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N"

# 3. 运行多步 MCTS 组合优化 & Fmoc-SPPS 固相合成路线与文献检索
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 4. 一键挂载到开源 Codex CLI（或直接用 `peppilot agent "..."` 连接任意 LLM）
peppilot mcp --install-codex
codex

# 5. 运行 110+ 项物理化学、受控作业、四阶段 Validator 与开源生态集成测试
pytest tests/peptide -q
```

## 📄 开源协议与致谢

本项目基于 **MIT License** 开源发布，致谢并整合了 `Boehringer-Ingelheim/pyPept`、`dfwlab/cyclicpeptide`、`adaptyvbio/protein-design-skills`、`MolecularAI/PepINVENT`、`MSDLLCpapers/PepThink-R1`、`houxuc-rgb/AgentPeptide`、`ndharms/peptide-agent`、`HannesStark/boltzgen`、`martinpacesa/BindCraft` 及 `MacromNex` 的开源工具、协议与技能规范。
