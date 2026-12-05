# 三值政策编译图与 22 篇 CCF A 论文的对照

本图放大开题报告图 3.1 的第（1）部分。左栏给招生条款和小区位置，中栏给逐校三值和集合核验，右栏给待判小区的可行学校组合，以及其他小区可提供的政策锚点。[高清图](../figures/module1_policy_compiler_zh.png) · [可编辑矢量图](../figures/module1_policy_compiler_zh.svg)

## 图中的三组名单如何复核

A、B、C 和小区位置是为解释编译过程构造的示例。三条学校范围构成完整的示例目录。A 校仅招青禾苑和桂园。B 校覆盖文桥路 15–89 号单号和东湾共片。C 校覆盖清溪东岸的围合区，另有松苑除外条款。东湾位于 C 校围合区内，其共片关系只在该片内生效。

| 小区 | 条款与地图提供的事实 | 按 A、B、C 汇总 | 经集合核验保留的所有名单 |
|---|---|---|---|
| 青禾苑 q | A 校点名。地址位于文桥路，门牌缺失。点位在清溪西岸。 | +1，0，−1 | {A}、{A, B} |
| 桂园 u₁ | A 校点名。文桥路 8 号未满足 B 校号段，点位在清溪西岸。 | +1，−1，−1 | {A} |
| 东湾里 u₂ | 在东湾共片区内，满足 B、C 两校条款。A 校的穷尽名单只含青禾苑和桂园。 | −1，+1，+1 | {B, C} |

**0 如何处理。** 未载门牌的原子条件保持自由。对青禾苑，既可以补全为“满足 B 校号段”，也可以补全为“未满足 B 校号段”，两者都与其余已知事实一致。地图能确定该小区位于 C 校唯一围合区之外，因而含 C 的名单会被排除。三值的原始对象是地理条件，图中矩阵展示各校条款合成后的状态。[条款编码、观测过滤与可满足性求解](../../src/multisource_zoning/policy_cnf.py)

**为什么有两路输出。** 对 q，`F_q` 是所有可行学校组合组成的集合族。对 u₁ 和 u₂，各自只剩一份完整名单，因而可以给其他小区组提供政策参照。完整名单可以包含两所学校。使用 `R_d` 时排除与 q 同组的参照，异组锚点的局部权重形成支撑度 `M_q`。候选校表征 `X_q` 还使用政策、名称词干、道路和水系阻隔等信息。[开题报告第 4–5 页，研究内容一与式（3.1）](../../2025级硕士研究生开题相关材料/开题报告正文.pdf#page=4) · [异组过滤实现](../../src/multisource_zoning/compiler.py)

**核验范围。** 对示例的三个小区分别枚举三校的全部 8 个子集，含空集。用项目的 `PolicyCNF` 固定整份名单，逐个检查与已知观测的相容性，并核对东湾适用的共片闭包。结果与上表一致。图采用开题报告式（3.1）的硬可行域定义。PACE-Zone 定型版在部分候选生成步骤也核验可满足性，并把 CNF 一致性作为后验评分的一项。图中只展开研究内容一。[可满足性实现](../../src/multisource_zoning/policy_cnf.py) · [候选构造](../../src/multisource_zoning/decoder_candidates.py) · [定型版后验](../../src/multisource_zoning/decoder_posterior.py)

**真实政策摘录。** 图底引文已对照深圳市龙岗区 2026 年小一学位申请指南第 13 页“振新小学”一行。该行明确远洋新干线为振新小学与南联学校的共享招生地段。认定具体楼盘或分期的完整名单仍需合并其他学校的适用条款。[区政府原件，第 13 页](https://www.lg.gov.cn/attachment/1/1722/1722313/12839768.pdf#page=13) · [项目保存的逐校条款](../../data/shenzhen/raw/龙岗区/policy_text.txt)

## 22 篇原文分别怎样影响这张图

逐篇核对下表所列的原文页、图或方法段。最直接的四处借鉴是 Snorkel 的原句与规则、HoloClean 的输入输出对照、RegionGen 的道路与水域局部图，以及 Semantic Probabilistic Layers 对合法输出空间的表达。下表给出每篇的具体落点，学区规则与可行名单依据本项目的定义。

会议分布为 ACL 4 篇、KDD 3 篇、SIGIR 1 篇、VLDB 4 篇、NeurIPS 5 篇、ICML 3 篇、PLDI 1 篇、AAAI 1 篇。VLDB 按研究论文对应的会议年度列示，同时标出 PVLDB 卷期。页码从链接 PDF 的第一页起算，使用作者版时同时给出正式会议信息。[CCF 人工智能](https://www.ccf.org.cn/Academic_Evaluation/AI/) · [CCF 数据库、数据挖掘与内容检索](https://www.ccf.org.cn/Academic_Evaluation/DM_CS/) · [CCF 软件工程、系统软件与程序设计语言](https://www.ccf.org.cn/Academic_Evaluation/TCSE_SS_PDL/)

| 序号 | 论文与会议 | 原文内容与本图的对应 | 核对位置 |
|---:|---|---|---|
| 1 | Liang 等，*Learning Dependency-Based Compositional Semantics*，ACL 2011 | 地理问句中的谓词和关系组成可执行的约束。对应将“在某路、门牌为单号且落在号段内”拆成可组合的条件。 | [图 2，第 3 页](https://aclanthology.org/P11-1060.pdf#page=3) |
| 2 | Dong、Lapata，*Coarse-to-Fine Decoding for Neural Semantic Parsing*，ACL 2018 | 作者把语义骨架与填入的具体值分开展示。本图保留完整的号段规则，同时单独标出小区缺少的门牌值。 | [图 1，第 3 页](https://aclanthology.org/P18-1068.pdf#page=3) |
| 3 | Guo 等，*Towards Complex Text-to-SQL in Cross-Domain Database with Intermediate Representation*，ACL 2019 | 原文把 SemQL 语法和实例并置。借鉴这一表达，在条款与输出之间保留三值矩阵和 CNF 核验。 | [图 2、3，第 2 页](https://aclanthology.org/P19-1444.pdf#page=2) |
| 4 | Wang 等，*RAT-SQL: Relation-Aware Schema Encoding and Linking for Text-to-SQL Parsers*，ACL 2020 | 用同一问句展示词语与不同表、列之间的连接。图中分别把小区名、路名、门牌连回相应的条款条件。 | [图 1，第 2 页](https://aclanthology.org/2020.acl-main.677.pdf#page=2) |
| 5 | Yang 等，*AddrLLM: Address Rewriting via Large Language Model on Nationwide Logistics Data*，KDD 2025 | 地址解析与地址实体识别在原图中有各自的输入与任务。这里分别列出已知路名和未知门牌，保留字段粒度。 | [图 2，第 3 页](https://arxiv.org/pdf/2411.13584#page=3) · [正式发表](https://doi.org/10.1145/3690624.3709425) |
| 6 | Ding 等，*MGeo: Multi-Modal Geographic Language Model Pre-Training*，SIGIR 2023 | 文本与周边地理实体共同描述地点。本图同时给出学校文字范围、小区点和河流，使 C 校排除可以从图上复核。 | [图 2，第 5 页](https://arxiv.org/pdf/2301.04283#page=5) · [正式发表](https://doi.org/10.1145/3539618.3591728) |
| 7 | Huang 等，*ERNIE-GeoL: A Geography-and-Language Pre-trained Model and its Applications in Baidu Maps*，KDD 2022 | 原图用地图说明地点文本的空间背景。本图给相同点位和小区名称，使读者能在地图与矩阵之间对应。 | [图 1，第 1 页](https://arxiv.org/pdf/2203.09127#page=1) · [正式发表](https://doi.org/10.1145/3534678.3539021) |
| 8 | Li 等，*Deep Entity Matching with Pre-Trained Language Models*，VLDB 2021，PVLDB 14(1) | 记录对以具体字段呈现，直接标出匹配判断。这里以 A 校列名与青禾苑的名称相符解释一次正命中。 | [图 1、2，第 2 页](https://www.vldb.org/pvldb/vol14/p50-li.pdf#page=2) |
| 9 | Ratner 等，*Data Programming: Creating Large Training Sets, Quickly*，NeurIPS 2016 | 示例函数能给出正、负或弃权。这里借用三种符号的表达，将 0 具体定义为地理观测不足。 | [作者版图 1，第 3 页](https://arxiv.org/pdf/1605.07723#page=3) · [会议记录](https://papers.nips.cc/paper_files/paper/2016/hash/6709e8d64a5f47269ed5cea9f625f7ab-Abstract.html) |
| 10 | Ratner 等，*Snorkel: Rapid Training Data Creation with Weak Supervision*，VLDB 2018，PVLDB 11(3) | 原句、规则和规则输出在一张系统图中对应。借此保留左栏政策措辞、中央的未知格，以及图底的真实原句。 | [图 2，第 3 页](https://www.vldb.org/pvldb/vol11/p269-ratner.pdf#page=3) |
| 11 | Varma、Ré，*Snuba: Automating Weak Supervision to Label Training Data*，VLDB 2019，PVLDB 12(3) | 原文展示规则只覆盖部分记录。图中 B 校对 q 可以暂不表态，同时其他学校的已知条件继续生效。 | [图 2 与第 3 节，第 3 页](https://www.vldb.org/pvldb/vol12/p223-varma.pdf#page=3) |
| 12 | Rühling Cachay 等，*End-to-End Weak Supervision*，NeurIPS 2021 | 原图分别画出弱监督源的输出与预测模型能用的特征。这里分别标出三值观测和向下游传递的候选校特征。 | [图 1，第 2 页](https://proceedings.neurips.cc/paper/2021/file/0e674a918ebca3f78bfe02e2f387689d-Paper.pdf#page=2) |
| 13 | Rekatsinas 等，*HoloClean: Holistic Data Repairs with Probabilistic Inference*，VLDB 2017，PVLDB 10(11) | 输入记录、约束编译、输出记录采用可对照的形式。本图以同一组 A、B、C 贯穿条款、矩阵和可行名单。 | [图 2，第 3 页](https://www.vldb.org/pvldb/vol10/p1190-rekatsinas.pdf#page=3) |
| 14 | Xu 等，*A Semantic Loss Function for Deep Learning with Symbolic Knowledge*，ICML 2018 | 作者用 one-hot、排序、路径三个具体结构表示输出约束。本图用漏掉 A 的 {B} 和带入 C 的 {A, C} 指明违规原因。 | [图 1，第 2 页](https://proceedings.mlr.press/v80/xu18h/xu18h.pdf#page=2) |
| 15 | Manhaeve 等，*DeepProbLog: Neural Probabilistic Logic Programming*，NeurIPS 2018 | 查询实例化后再映射到逻辑结构。对应在“可满足性”一行指出要代入整份候选名单和该小区的事实。 | [图 1、推理段落，第 4 页](https://proceedings.neurips.cc/paper/2018/file/dc5d637ed5e62c36ecb73b654b05ba2a-Paper.pdf#page=4) |
| 16 | Ahmed 等，*Semantic Probabilistic Layers for Neuro-Symbolic Learning*，NeurIPS 2022 | 将输出空间的合法结构显式表示。图中先列政策允许的两份完整名单，供后续模块处理。 | [图 2，第 4 页](https://proceedings.neurips.cc/paper_files/paper/2022/file/c182ec594f38926b7fcb827635b9a8f4-Paper-Conference.pdf#page=4) |
| 17 | Wang 等，*SATNet: Bridging Deep Learning and Logical Reasoning Using a Differentiable Satisfiability Solver*，ICML 2019 | 图 1 的已知变量与待补全变量分列。本图对 B 校保留两种可能赋值，实际示例核验使用项目的精确 SAT 求解器。 | [图 1，第 3 页](https://proceedings.mlr.press/v97/wang19e/wang19e.pdf#page=3) |
| 18 | Li 等，*Scallop: A Language for Neurosymbolic Programming*，PLDI 2023 | 逻辑程序把输入事实、规则和导出关系逐一写出。本图把“东湾片内”这一前提写在共片关系旁，避免向 q 的位置推广。 | [图 3，第 5 页](https://arxiv.org/pdf/2304.04812#page=5) · [正式发表](https://doi.org/10.1145/3591280) |
| 19 | Giunchiglia、Lukasiewicz，*Coherent Hierarchical Multi-Label Classification Networks*，NeurIPS 2020 | 原文图示标签关系对联合输出的约束。本图展示适用地块内两校共同进入一份名单，具体关系由招生条款指定。 | [图 1，第 2 页](https://proceedings.neurips.cc/paper_files/paper/2020/file/6dd4e10e3296fa63738371ec0d5df818-Paper.pdf#page=2) |
| 20 | Chen 等，*A Data-driven Region Generation Framework for Spatiotemporal Transportation Service Management*，KDD 2023 | 作者将障碍物和路网画在局部图上，展示围合单元。这里用河线、道路与局部填色，使 q 在围合区外这一事实可读。 | [图 2、3，第 5 页](https://hufudb.com/static/paper/2023/SIGKDD23_chen.pdf#page=5) · [正式发表](https://doi.org/10.1145/3580305.3599760) |
| 21 | Guan 等，*Contextual Stochastic Optimization for School Desegregation Policymaking*，AAAI 2025 | 原图让地理单元、学校范围与约束进入学区重划模型。这里参照其地理输入画法，输出采用本项目要恢复的现行学校名单。 | [作者版图 2，第 4 页](https://arxiv.org/pdf/2408.12572#page=4) · [正式发表](https://ojs.aaai.org/index.php/AAAI/article/view/35020) |
| 22 | Bach 等，*Learning the Structure of Generative Models without Labeled Data*，ICML 2017 | 作者在模型中区分标注源的弃权和来源之间的依赖。本图用 0 表示观测不足，用独立的一行表达两校共片关系。 | [第 2 节，第 2 页](https://proceedings.mlr.press/v70/bach17a/bach17a.pdf#page=2) |
