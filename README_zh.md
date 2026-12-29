<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot" width="112" />

# PepPilot（多肽领航员）

**大环肽、套索肽与交联双环肽的计算设计与结构分析**

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)

[English](README.md) · [快速上手](#快速上手) · [研究示例](#研究示例) · [基准评测](#基准评测) · [引用](CITATION.cff)

</div>

设计套索肽时，哪些残基在环内，哪些构成环外的肽尾？比较双环肽类似物时，怎样保留原有的交联位点？PepPilot 支持在序列中标明连接关系，核对生成的分子结构，再比较不同修饰对分子性质的影响。

你可以直接使用 PepPilot 的开源命令行工具，也可以接入大模型，让智能体根据结构检查结果提出下一批候选。下面的入门示例无需大模型或 API 密钥。

## 快速上手

建议在新建的 Python 3.11 或更高版本虚拟环境中运行以下命令。

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
python -m pip install ".[peptide]"
python examples/quickstart_pipeline.py
```

运行[示例](examples/quickstart_pipeline.py)后，可以从输出中核对三个问题。

| 研究问题 | 如何看结果 |
| --- | --- |
| 双环肽的哪些残基与交联剂相连？ | `locked_anchors` 列出与 TBMB 相连的第 2、5、8 位残基。 |
| 哪些类似物值得优先考察？ | 示例用**模拟实验数据**对候选排序，演示如何处理只给出上限或下限的测量值，并列出三个候选。 |
| 提交的结构能否用于三维几何检查？ | 三维构象通过检查，`conformer_geometry_passed` 为 `true`。二维对照因缺少三维坐标被拒绝，原因为 `missing_3d_coordinates`。 |

几何检查通过，只说明该构象符合示例设定的结构标准。亲和力、透膜性和生物活性仍需实验验证。

## 研究示例

### 核对成环位置和手性

```bash
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --developability
```

这里的 `dF` 表示 D-苯丙氨酸。N 端氯乙酰基与第 7 位半胱氨酸形成硫醚键，末端的 `T-W-D-S` 留在环外，构成肽尾。对照输出中的 `canonical_biln` 和 `canonical_helm`，可以核对 BILN 与 HELM v2 对同一连接关系的表示。输出还包括电荷和分子描述符，便于比较类似物。

PepPilot 支持首尾成环、二硫键环、内酰胺环、硫醚环以及 TBMB、TATA、DBMB 交联。涉及非天然氨基酸或主链 N-甲基化时，请先查看[支持的写法](src/peppilot/chemistry/notation.py)。[单体目录](src/peppilot/assets/pypept_monomers.csv)中的部分条目仅供检索。

### 固定双环骨架，比较类似物

```bash
peppilot optimize "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --max-candidates 12
```

这条命令会保留三个交联位点，枚举其他位置可选的单体替换。比较候选前，先核对 `locked_positions` 是否与原设计一致。已有实验数据时，可以参考[示例中的排序方法](examples/quickstart_pipeline.py)，保留测量值的上下限信息。

### 查阅合成文献和实验数据

- 在 `peppilot synthesis` 后输入多肽表示式，查看合成中可能遇到的困难和相关文献。具体实验条件请回到原文核对。
- 运行 `peppilot dbs` 查看数据库目录和本地数据状态。统一查询接口支持在线检索 ChEMBL，也可以读取本地的 CycPeptMPDB（`PEPPILOT_CYCPEPTMPDB_CSV`）和 DBAASP（`PEPPILOT_DBAASP_DIR`）。
- 比较实验结果时，先核对测定方法和单位。例如，PAMPA 和 Caco-2 的透膜性数据应分开分析。若本地数据库尚未配置，空结果不能说明该多肽缺少实验记录。

### 判断结合姿态是否合理

提供受体结构和参考相互作用后，[口袋分析工具](skills/native/pocket-macrocycle-docking/SKILL.md)会列出候选复现了哪些接触、缺少哪些接触，以及哪些位置存在空间碰撞。比较两个姿态时，要同时看接触和碰撞。一个姿态即使复现了更多接触，也可能因碰撞而得分更低。

<p align="center">
  <img src="docs/assets/peppilot_architecture_zh.svg" alt="PepPilot 如何在多肽设计中衔接分子表示、结构计算与反馈" width="100%" />
</p>

PepPilot 提供分子连接关系与手性、构象几何、受体界面和分子动力学轨迹四类检查。**判断候选是否可用时，请核对本次实际完成了哪些检查。** 入门示例检查构象几何，下方评测考察静态结合姿态，两者均未评估分子动力学稳定性。

## 基准评测

我们用四种大模型完成了 [AnewDesignBench](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 公开的两道硫醚大环肽设计任务。表中每个靶点的**静态得分**为四种模型的等权均值，满分 40 分。前两组共用同一个初始提案，后三组使用相同的姿态优化方法。

| 方法 | BRD4 | IL-1β | 均分 |
| --- | ---: | ---: | ---: |
| 单次提案，按质心放置 | 0.00 | 0.00 | 0.00 |
| 单次提案，优化姿态 | 15.00 | 8.67 | 11.83 |
| 独立采样四次，优化姿态后择优 | 16.67 | 3.00 | 9.83 |
| PepPilot 多轮反馈 | 18.33 | 11.00 | 14.67 |

PepPilot 与四选一方法的分差在 IL-1β 上更大。**两组的搜索预算不同。** 在四种模型与两道任务的八组比较中，PepPilot 共记录 275 次构建，四选一方法共记录 32 次。仅凭这组结果，还无法区分反馈本身和额外搜索各自带来的收益。完整基准另有 60 分来自分子动力学评估，本次未计算该项。

![各模型和靶点的静态得分，以及两种搜索方法的构建次数](docs/assets/peppilot_ablation_chart.svg)

在仓库根目录运行以下命令，即可用 Python 标准库从[公开评分记录](examples/results/anewdesignbench_peptide_ablation.json)复算表格。

```bash
python examples/recompute_ablation_table.py
```

如需重新调用模型并生成候选，请使用[评测脚本](examples/evaluate_anewdesignbench_peptides.py)，另行准备基准数据和模型服务。

## 接入大模型

如果本地已部署支持工具调用、兼容 OpenAI 接口的模型，可将以下命令中的服务地址和模型名称替换为实际配置。

```bash
peppilot agent "检查 clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7) 的成环位置，说明哪些残基构成环外肽尾。" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B
```

使用云端模型时，通过 `--api-key-env` 指定存放密钥的环境变量名。默认配置下，调用失败后不会自动切换到其他服务商。处理未公开的序列或结构前，请确认数据将发送到哪里。

使用 MCP 客户端时，可通过 `peppilot mcp` 启动标准输入输出服务。使用 Codex CLI 时，可运行 `peppilot mcp --install-codex` 注册服务。

## 资料与引用

- [技能与适配器](skills/README.md) · [计算任务说明](docs/peptide/README.md) · [示例目录](examples/README.md)。运行 `peppilot doctor` 可检查本地依赖。部分计算需要额外安装软件或下载模型权重。
- [参与贡献](CONTRIBUTING.md)。反馈问题时，请提供可公开的输入示例、预期结果和实际输出。
- [引用 PepPilot](CITATION.cff) · [MIT 许可证](LICENSE) · [第三方来源与致谢](NOTICE)。
