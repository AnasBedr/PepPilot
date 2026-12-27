# PepPilot（多肽领航员）

**面向 OpenAI Codex 智能体底座、以物理化学证据为约束的多肽、大环肽与交联双环肽自主发现操作系统**

[English](README.md) · [Codex 智能体宪章 (`AGENTS.md`)](AGENTS.md) · [受控计算与校验协议](docs/peptide/README.md) · [可复现容器规范](containers/peppilot/Dockerfile)

**PepPilot** (`peppilot`) 采用 **“Codex CLI 前端底座（MCP 2025-11-25 协议）+ 裸 `bioma-infra` 纯标准库闭环内核（SHA-256 哈希链账本、ATMS 依赖回滚、Anytime-Valid Tobit $e$-值、删失感知多目标 GP）+ `bioma-peptide` 零信任受控多肽物理化学计算与四阶段确定性科学 Validator”** 的融合架构，专为线性肽、首尾环肽、二硫键/内酰胺环肽以及 TBMB/TATA/DBMB 交联双环肽的干湿闭环研发打造。

---

## 六大核心能力升级

1. **大环肽与双环肽 BILN / HELM 确定性编译器（`peppilot.chemistry.notation`）**：
   彻底解决线性 FASTA 无法表达双环/非天然修饰、而 LLM 裸写大环 SMILES 极易写错手性与环闭合的痛点。支持扩展 **BILN**（如 `ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)` 或 `cyclo(G-A-V-dA-meL-Aib-F)`）与 **HELM v2** 双向无损互转，精确计算 pH 依赖质子化微态（含 `+1` 硫鎓交联锚点）、D-构型氨基酸、主链 N-甲基化及非天然氨基酸（`Aib`, `Nle`, `Orn`, `Dab`, `Hyp`, `Cha`, `Nal`, `hSer`），直接输出 RDKit 权威拓扑与 `chemical_hash`。
2. **靶点条件从头生成协议 + RDKit 权威化学投影（`peppilot.design.generators`）**：
   对接 RCSB 实验结构核查与 **BoltzGen** 靶点热点条件化环肽/双环肽扩散生成协议，并强制将生成候选投影回 RDKit 权威化学图与立体化学校验。
3. **锚点锁定的单体级药物化学改造算子与删失感知多目标 GP 优化**：
   自动识别并锁定交联锚点（杜绝额外 Met/Cys 引起的区域异构体错乱），系统枚举降低氢键供体（`-1 HBD`）提升透膜性的**选择性 N-甲基化**、抗胰蛋白酶/糜蛋白酶降解的 **D-氨基酸翻转** 与 **NNAA 生物电子等排体替换**，并接入支持 `<`/`>` 删失实验观测（如 `Kd > 100 uM`）的异方差 Tobit-EI 高斯过程代理模型推荐下一轮多样化 Pareto 候选批次。
4. **四阶段确定性科学 Validator 体系（`peppilot.validators.suite`）**：
   严格解耦 `execution_status`（程序退出码 0）≠ `artifact_validation_status`（SHA-256 制品完整）≠ `scientific_validation_status`：
   - `graph/1.0`：锁 RDKit 版本的同分异构手性 SMILES、形式电荷与单连通分量核验；
   - `conformer_geometry/1.0`：3D 共价键长畸变、分子内重原子碰撞与非脯氨酸顺式酰胺平面性门控；
   - `complex_interface/1.0`：受体-多肽链间碰撞排查、界面接触原子/极性氢键网络计数、P2Rank 口袋质心保持率与交联共价键（如 `SD-CM`）几何核验；
   - `md_stability/1.0`：多复本（Multi-replica）控温稳定性、受体主链 RMSD 与后期配体结合姿态 RMSD 漂移斜率检验。
5. **两级受控持久化科学作业 Broker（`peppilot.jobs.broker`）**：
   - **`exploratory_template`（探索级受控模板）**：运维锁定二进制与源码 SHA-256 及资源预算上限，开放白名单类型化槽位（如 `notation`、`pH`），让 Agent 高吞吐自主迭代探索；
   - **`production_qualified`（生产级冻结准入）**：保留严格的经审核 RESP 残基参数包（`MSU/NMU/CMU/TMB`）与 GPU 引擎 Canary 资格门禁，守护高成本生产 MD。
6. **Codex CLI 原生集成、防篡改谱系回溯与容器化沙箱**：
   提供零第三方 SDK 依赖的 `peppilot-mcp`（MCP 2025-11-25，共 16 个工具）、根目录 `AGENTS.md` 科学宪章、精简纯粹的 15 个多肽核心 `SKILL.md`、SHA-256 `journal.jsonl` + `lineage.json` 因果谱系回溯，以及一键构建的 `containers/peppilot/Dockerfile`。

---

## 快速上手

```bash
# 1. 安装并自检科学环境
pip install -e ".[peptide,dev]"
peppilot doctor

# 2. 一键注册到 OpenAI Codex CLI
peppilot mcp --install-codex
codex

# 3. 命令行编译与单体级优化示例
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability
peppilot optimize "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --max-candidates 40

# 4. 运行测试套件
pytest tests/peptide -q
```
