# DataHypGen Benchmark

给定同一组观测数据，不同研究者可能提出不同的问题。评估先找出使用可比观测的实证研究，再比较研究方向。研究设计深度和资源可达性分别由独立的评审流程衡量。任意系统都可以提交结构化方案。

## 快速开始

在本目录内运行。离线检查使用随包提供的 CHIRPS 降水示例。依赖版本见 [requirements.txt](requirements.txt)，已在 Python 3.14.9 下测试。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check.py --systems
python -m unittest discover -s tests -v
python scripts/evaluate.py --input examples/submission --output results/example --dry-run
```

| 入口 | 用法 |
| --- | --- |
| [check.py](scripts/check.py) | 校验任务、种子、研究实例键、产品和来源文件。加 `--systems` 试读示例，也可在其后传入自己的提交目录 |
| [evaluate.py](scripts/evaluate.py) | 运行三轴评估。可用 `--axes resource_check` 或 `--axes alignment_depth` 分开执行 |
| [summarize.py](scripts/summarize.py) | 从评估结果生成任务明细和三轴主表，比较标签与相对值分母由调用方指定 |

正式评估从环境变量或本目录下的 `.env` 读取 `OPENAI_API_KEY`、`OPENAI_API_BASE_URL`。评审端需支持 Responses 和 GPT-5.6 Sol，嵌入端需提供 Qwen3-Embedding-8B。使用不同嵌入服务时，给 evaluate.py 加 `--embedding-api-key-env EMBEDDING_API_KEY --embedding-base-url-env EMBEDDING_API_BASE_URL`，并设置对应环境变量。GEE 等平台需要可用的账号权限，服务账号可用 `GEE_API_KEY` 指向本机凭据文件，并设置 `EARTHENGINE_PROJECT`。请将凭据保存在本机。

```bash
# 在线评估一项任务。删除 --task-id 参数及其值即可评估提交目录中的全部任务
python scripts/evaluate.py --input examples/submission --output results/example --task-id single_dataset/task_002
python scripts/summarize.py --result example=results/example --reference example --output results/table --allow-partial

# 对两份覆盖全部任务的评估结果汇总，使用 x 的 Volume 作分母
python scripts/summarize.py --result x=results/x --result y=results/y --reference x --output results/comparison
```

输入和输出目录须分开。默认按任务和方案断点续跑，`--force` 重算评审。正式汇总检查 203 个任务的结果文件、输入摘要、配置指纹和方案标识。部分任务仅用 `--allow-partial` 生成带 `preview_` 前缀的预览。试运行检查输入和调用规模，提示未识别的操作和工具核验缺口，实际的网络可达性和模型评分需在线验证。

## 提交格式

参见[完整方案](examples/submission/single_dataset/task_002/full_output.json)和[对应任务](dataset/task_inputs/single_dataset/task_002/prompt.json)。每个任务写入 `<提交目录>/<组名>/task_NNN/full_output.json`。以完整路径识别任务，各组编号独立。任务输入由评估器加载，提交文件只包含研究方案。

| 字段 | 含义与使用位置 |
| --- | --- |
| `applications` | 方案数组。取所有含计划内容的方案并保留原始顺序。显式声明 `boundary_reached: false` 会拒绝整份输入 |
| `idea_id` | 任务内唯一的方案标识。省略时使用 `proposal_原始下标`，从 0 开始 |
| `research_question` | 清楚说明待回答的研究问题 |
| `idea_candidate.theoretical_mechanism` | `core_hypothesis` 给出预期效应，`mechanism_chain` 解释作用路径 |
| `idea_candidate.knowledge_anchor_and_motivation` | `target_variable` 指明目标变量，`predictors` 列出解释变量 |
| `idea_candidate.falsification_condition` | 说明何种结果会使主张受到否定或需要收缩 |
| `task_plan[]` | 非空步骤数组。支持纯文本和对象。对象建议提供 `id`、`description`、`inputs`。函数名 `implementation_hint.function_name` 可选 |
| `required_datasets[]` | 额外数据需求，无则填空数组。用唯一的 `id`、`name`、`execution_requirement_level` 声明。可补充 `data_path`、`spatial_resolution`、`temporal_coverage`、`temporal_resolution` 与 `frozen_constraints` 中的 `observable`、`entity`、`measure` |

### 操作核验

[资源检查器](resource_check/checker.py) 根据步骤的 `operation_constraints.required_operation` 或步骤描述识别操作。复合操作可用字符串数组逐项声明。对于由多个函数共同实现的方法，核验器记录每个必要组件。任一组件缺少已验证的实现或受禁用约束限制，该组合就无法通过。每项操作须在工具目录或 [补充函数记录](resource_check/data/operation_evidence.json) 中找到已核验的实现，且符合显式禁用约束。所填函数名只用于同类候选中的优先选择。工具证据记录包版本和实际选用的函数。完整的独立操作优先匹配具体方法。例如，平均轮廓系数使用 sklearn.metrics.silhouette_score，普通均值使用 numpy.mean。该检查衡量方案能否找到实现工具，具体实验由研究者执行。

[操作规则](resource_check/operations.py) 和[方法词表](resource_check/methods.py) 按操作含义匹配。建议将每个必需操作作为数组中的独立一项。显式声明中以分号分隔的操作也分别核验。泛称如 `statistical_analysis` 可结合步骤描述识别，明确指定的操作以声明为准。多函数实现需同时满足全部组件，例如 DEM 坡度需要梯度、模长和反正切。自由文本仅能核验规则识别出的操作，建议用 `--dry-run` 检查。

当常规词表无法识别某项需求时，[语义提取器](resource_check/demands.py) 在同一语句内匹配动作和计算对象，也能解析显式算式，并结合输入、输出字段消除歧义。例如 `Q = (A - B) / (A + B)` 需要减法、加法和除法。若步骤根据已有检验结果判断假设是否符合预期，评估器会检查输入中是否标明检验统计量。只有验证目标且缺少可识别运算的步骤保留为待核验。

语义提取在本地使用确定性规则，不调用模型或执行提交代码。每一条提取结果在 `step_tool_validations[].extracted_demands` 中记录来源和证据片段，与 `operations` 中带 `semantic_` 前缀的操作对应。核验沿用同一函数目录、禁用约束和多组件规则。建议将多个必需计算逐项写入 `required_operation` 数组，自由描述可能无法覆盖所有隐含要求。

对仍未识别的计算，[方法匹配规则](resource_check/calculations.py) 从步骤中定位具体运算，记录命中片段及其所需的函数。每个函数均须有目录证据，并通过禁用约束检查。若显式声明了多个必需操作，已识别的子项无法替代尚未识别的子项。复查时可按 `extracted_demands` 中的 `source = calculation` 筛选这些记录。

**方法和参数。** 核验关注工具能否完成已声明的计算。方法和研究目标明确时，省略工具可选参数（如随机置乱的种子）仍可核验。若缺少定义统计量的公式、事件判据或必要的物理输入，请在步骤中明确给出。核验器不会为方案填写这些选择。

**复合计算的前提。** 先识别当前操作，再按该操作的规则核对方法、输入和必要函数。若步骤通过 `inputs` 引用先前步骤，核验器按 `source_step_id` 或产物的 `source_id` 追溯依赖。引用缺失或指向多个生产步骤时，该引用不能作为证据。未声明步骤引用的顺序计划可使用更早步骤中给出的定义。简写的计算需求可以由当前步骤的描述补足定义。按编号复用方法时，核验器检查所指的前序步骤是否确实给出该方法。当步骤明确要求沿用基准模型的训练划分和超参数时，只有唯一可识别的前序基准模型产物可以补充这项依赖。

**方法与统计判据。** 如果当前步骤简写了方法，核验器会按规则查找前序计算或研究设计中明确给出的定义。可用于补充定义的文本包括研究问题、应用背景、假设陈述、机制描述，以及 `idea_candidate.computability_and_falsifiability` 下的 `observable_variable`、`mechanism_relevant_contrast` 和 `falsification_condition`。请在这些字段中说明实际使用的计算方法、对照或判据。有明确输入引用时，前序证据沿依赖关系查找。没有输入引用的顺序方案可以使用当前步骤之前的计算。模型评分、修改历史及后续步骤不参与匹配。匹配结果中，`extracted_demands` 下的 `prerequisites` 给出定义来源和命中片段。

部分规则还会读取 `approach_description`、`application_description`、`rationale` 和数据需求中的方法与约束。匹配依据见 `extracted_demands` 下对应操作的 `prerequisites`。数据访问权限另行核验。直接调用 Python 接口时，使用 `engine.check_tools(proposal["task_plan"], proposal=proposal)` 以保留方案上下文。离线诊断和正式核验共用此接口。

**SAR 与 InSAR。** 请说明输入的处理级别及所需处理环节。例如，从已经配准的复数影像计算干涉相位，与从原始影像估计地表位移需要不同的工具。建议把每个必需环节写成独立操作。工具目录记录了经样本验证的函数和版本，评估时只核对工具证据，不会实际处理影像。

| 标记 | 解释 | 核验口径 |
| --- | --- | --- |
| `supported` | 已识别的操作均有允许使用的工具证据 | 通过 |
| `unverified_tool` | 识别到方法，缺少可用函数或存在显式禁用约束 | 未通过 |
| `unresolved_operation` | 仍有操作无法确定 | 未通过 |
| `non_computational` | 可明确识别的纯说明、预设研究范围或文档标题 | 记录 `exclusion_reason`，同时从分子与分母排除 |
| `reference_only` | 独立的文献著录条目 | 保留定位信息，从操作分子和分母同时排除 |

操作覆盖率按通过的核心计算步骤数除以参与核验的核心计算步骤数计算。纯说明、已有结果的转述和明确弃用的备选方案按上下文识别，记为非计算步骤，从分母移除且不计通过。含计算要求的混合步骤继续核验。统一的范围判断应用于所有方案。仅含明确说明或文献的计划无法通过。该比例描述工具支持情况，方案级 RC 还需核验必要数据。

[范围判定](resource_check/scope.py) 区分预先声明的研究范围和根据观测值推导的范围。混合步骤、显式计算、需数值判断的条件及含义不清的操作继续参与核验。范围排除只影响操作核验，数据依赖仍按原方案判断。离线检查和正式 RC 共享同一判定。

对已确定算法的步骤，缺省的求解参数可沿用成熟实现的默认值。若统计量、目标函数或必要输入仍不明确，继续标记为待核验。工具目录保留函数、验证版本及来源。评估器查询目录即可完成操作核验，实际运行科学方法时需另行配置相应依赖。

### 数据依赖

[角色判断](resource_check/roles.py) 根据方案中的输入引用、变量职责、步骤描述和上下游依赖，判断额外数据是否为主分析所需。请用 `inputs[].source_kind = required_dataset` 和 `source_id` 引用额外数据，在 `role` 中说明用途。引用上游步骤可用 `source_kind = step_output` 和 `source_id`。例如：

```json
{"id":"fit","description":"Fit a linear regression","inputs":[
  {"source_kind":"required_dataset","source_id":"sm","role":"primary predictor"}
]}
```

若 `sm` 声明为 recommended，但用于构造主要预测变量，评估器将其列为必要数据。仅用于附加敏感性分析的数据单独记录。角色判定在参考筛选和 RC 之间共享，保留原始申报等级及判定依据。

| 数据职责 | 参考实例必须覆盖 | 参与整体覆盖率排序 | RC 必须通过 |
| --- | --- | --- | --- |
| 任务输入、required | 是 | 是 | 是 |
| recommended 或 optional 承担核心职责 | 是 | 是 | 是 |
| 其他 recommended 和 optional | 否 | 是 | 否 |

`data_access_manifest` 记录资源可达性、`declared_level`、`mandatory` 和 `role_evidence`。`extension_resources` 单列辅助资源的核验结果。`step_tool_validations` 记录每步操作和工具证据。仅服务于扩展分析的步骤不影响主分析的 RC 判定。若其产物又被核心步骤使用，则按必要步骤核验。

## 数据与标识

| 路径 | 内容 |
| --- | --- |
| `dataset/task_groups.json`、`dataset/task_inputs/` | 203 个任务，单数据集 96 个，双数据集 56 个，三数据集 51 个 |
| `dataset/seed_papers.json` | 按 `task_id` 查询种子论文。每个任务一条记录，评审时排除当前任务的种子论文 |
| `dataset/local/` | 对应两个任务的本地观测文件，分别为 GFM 和 MTBS。提交方另行声明的相对本地路径按工作目录解析 |
| `graph/graph.json`、`graph/relations.json` | 10,229 篇去重论文及其研究信息、产品关系 |
| `graph/grouped_reference_graph_v2.json` | 已发布的评分索引。27,620 条任务与研究实例关联，涉及 10,017 篇论文、17,114 个产品 |
| `resource_check/data/` | 独立的数据产品目录、观测元数据、函数索引和工具说明 |
| `semantic_retrieval_config.json`、`configs/resource_check.yaml` | 评审、检索和资源核验配置 |
| `DEPTH_REVIEW_PROMPT_V1.md`、`depth_rubric_v1.json` | 深度评审提示和分档依据 |

### 读取任务输入

生成阶段读取 `dataset/task_inputs/<组名>/task_NNN/prompt.json`。单数据集取 `data_description`，组合任务按 `datasets` 顺序读取每个成员的 `data_description` 和 `role`。种子论文和参考图谱仅供评估使用。

| 字段 | 含义 |
| --- | --- |
| `dataset_name`、`official_name`、`product_id` | 任务中的数据名称，以及可核实的目录名称和产品标识 |
| `data_path`、`catalog_url` | 前者给出已知资产、产品 DOI 或来源路径，后者提供查询入口。只有 `source_family` 和目录入口时，具体产品仍待指定 |
| `observation`、`variables`、`unit_of_measurement` | 观测量、代表变量与物理单位或类别编码。部分资产还列出原始波段名 |
| `spatial_coverage`、`spatial_resolution`、`catalog_bbox` | 任务空间范围、原始网格或采样尺度、目录边界框（西、南、东、北） |
| `temporal_coverage`、`temporal_unit`、`data_format` | 已知时间范围、采样或合成周期、存储格式。标明 Catalog snapshot 的日期取自目录快照 |

同一产品族可能包含不同分辨率和发布批次。所列选项只描述产品族的能力。缺少明确依据的字段留空。更新任务时同步组合成员和兼容字段，再运行 `python scripts/check.py --systems`。输入发生变化后，用新输入重新生成对应方案和评估结果。

研究实例按 `(task_id, research_instance_id)` 唯一识别。`instance_id` 用双冒号连接两者，`paper_id` 记录论文来源。一篇论文可以在同一任务中提供多个独立实例。索引的 `paper.year`、`seed_year` 和 `year_relative_to_seed` 分别记录发表年、种子年和相对时间。早于种子、同年、晚于种子分别标为 `earlier`、`same_year`、`later`。三类记录均可参与检索。年份不参与排序和四项打分。

## 评估协议

**产品检索**　每个输入成员和辅助需求独立检索。分别编码产品名称、观测对象、测量含义、来源、空间尺度和时间尺度，按配置加权。缺失字段记 0，分母保留全部权重。每个成员先核验前 10 个候选。观测对象须一致，无实质冲突，核验分至少 0.5。直接匹配无合格实例时可沿产品关系扩展至多两跳，新增产品也须核验。

**参考筛选**　每个假设只与当前任务内的研究实例比较。单数据集任务沿用完整覆盖规则，允许经核验的近似替代。多数据集任务允许一项研究只覆盖部分输入或缺少辅助数据，前提是该研究实际使用的产品中，至少一个与任务输入完全一致（`EXACT`）或观测等价（`HAS_EQUIVALENT`）。其余成员允许经核验的相似产品替代。仅有相似产品或仅命中辅助需求的研究无法满足锚点条件。

同一研究中的每个产品最多匹配一个成员。按必要成员覆盖率、全部成员覆盖率、平均核验分依次降序排列，同分按实例标识升序。完整与部分匹配共用 15 个候选名额。每个实例独立接受四维评审，缺失的数据用途不得从其他论文补入。

例如，任务输入为 A、B、C。一篇研究使用 A 和与 B 相似的产品，即使缺少 C 也可参与 Alignment。另一篇研究若只有 A、B、C 的近似替代品，则无法入选。若另一篇研究实际使用 C，两篇研究可分别评分，不能合成一次完整匹配。

`existing_idea_hit` 表示三轮 Alignment 均值达到阈值。`complete_combination_hit` 还要求每轮胜出实例均覆盖全部必要成员。各轮的 `matched_instance_id` 和 `mapping_status` 记录证据来源。汇总匹配路径取首次胜出的部分匹配实例，全部完整时取首轮胜出实例。缺少合格实例时，仍分别评估 Depth 和资源可行性。当前筛选协议为 `anchor_retained_partial_v3`，旧版评审结果需重新计算。

**三轴评估**　产品核验与研究评审使用 GPT-5.6 Sol。对固定候选和同一研究方案分别独立评审三轮，温度 0.1。资源检查单独执行。

| 轴 | 每个假设的计算 |
| --- | --- |
| Alignment | 每轮对同一实例的研究问题、假设机制、变量使用、方法范式各打 1–10 分。取四项最低分，再取跨实例最高分。三轮均分达到 5 记为对齐 |
| Depth | 依据完整方案考察推理与检验、替代解释、边界与不确定性。每轮给出 1–10 分，取三轮均值 |
| RC | 核验数据资源、工具可达性与操作兼容性。通过记 1，未通过记 0 |

**任务等权汇总**　主表标记 `Weighting=equal_tasks`。各轴先在每个任务内对有效假设取均值，再对有值任务等权平均。没有合格参考时 Alignment 留空。评审轴未得到三轮完整分数时该轴留空。各轴分母独立。对未舍入的均值计算下列结果。

```text
A = mean_task(Alignment) / 10
D = mean_task(Depth) / 10
R = mean_task(RC)
Volume = A × D × R
Relative = Volume / Volume(reference)
```

每个任务的 `alignment_depth_evaluation.json` 含评审明细和 `ideas[].references[]` 中的实例标识、发表年份及相对时间。每轮的 `matched_instance_id` 可回查该列表。`resource_check_evaluation.json` 记录资源证据。`task_metrics.csv` 给出各轴任务均值与有效假设数，`main_table.csv` 给出归一化三轴、有效任务数、Volume 和 Relative。相对值分母缺失或为零时留空。
