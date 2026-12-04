# Text2Sql-GRPO — 项目

**代码与复现资源**

- 完整代码：[pytrio_jev](https://github.com/pk7j7sqryy-ops/Text2Sql-GRPO.git) 
- 训练数据：种子数据+人工
- SwanLab：[查看本次实验公开的训练记录](https://swanlab.cn/@js9527/grpo-qwen35-4b-text2sql/v1/2qwe8d/runs/jggdvyum0oeje44a6k4rn/chart?utm_source=website_qr&utm_medium=qr_scan)
- PyTRIO：[官网](https://pytrio.com) / [官方文档](https://docs.pytrio.com/docs)

直接看结果

| 指标     | GRPO 前（baseline） | GRPO 后           | 变化               |
| ------ | ---------------- | ---------------- | ---------------- |
| pass@1 | 38.78% (19/49)   | 77.55% (38/49)   | **+38.77pt（翻倍）** |
| pass@8 | 59.18% (29/49)   | 79.59% (39/49)   | +20.41pt         |
| 逐样本正确率 | 36.73% (144/392) | 74.49% (292/392) | +37.76pt         |

## 1. 设计目标与边界

初始数据较差，
============================================================  
rollouts 准确率事前测评  
============================================================  
pass@1 准确率 : 38.78%  (19/49)  
pass@8 准确率 : 59.18%  (29/49)  
逐样本正确率 : 36.73%  (144/392)  
无 gold 题数  : 1（排除在准确率分母外）

为解决准确率较低问题，采用grpo，`grpo` 当前提供一条围绕 Text-to-SQL 的实验链路：从现有 DataAgent 收集 SQL 生成 prompt 和可用 gold 结果；对 prompt 做独立多次采样并分析奖励分布；训练入口则基于同一批 messages 在线采样、计算奖励和组内优势，更新策略模型 LoRA 参数。

当前能力不等同于完整的模型生产闭环：仓库中可见训练权重保存和离线 rollout 分析，但未发现独立的训练后 held-out 评估、模型部署/推理适配、数据集版本管理或实验自动化流水线。

## 2. 技术框架

| 层次 | 当前实现 |
|---|---|
| 语言与环境 | Python `>=3.12`；依赖由根目录 `pyproject.toml` / `uv.lock` 管理，日常通过 `uv` 运行。 |
| 主 Agent | LangGraph 编排 DataAgent，LangChain 及其模型集成负责提示词和 LLM 调用。采集脚本复用主应用已编译的 Agent graph。 |
| 采样与训练模型 | 离线采样使用 LangChain `ChatOpenAI` 兼容客户端；在线训练使用 PyTRIO 的服务、采样和训练客户端，当前默认基座模型配置为 `Qwen/Qwen3.5-4B`。实际运行模型以命令行和环境配置为准。 |
| 数据访问 | SQLAlchemy async session 与 `asyncmy` 连接 MySQL；训练/采样奖励在数据库上执行 SQL、`EXPLAIN` 并读取结果。采集完整 Agent 流程还依赖主应用配置的 MySQL、Elasticsearch、Qdrant、embedding 和模型服务。 |
| 训练监控 | 可选 SwanLab 记录训练实验；训练权重由 PyTRIO 保存。 |
| 配置 | `grpo/.env` 与命令行参数；密钥、数据库凭据和内部端点属于运行环境配置，不应写入文档或提交。 |

## 3. 模块划分

| 模块            | 入口/文件            | 职责与边界                                                                                                                                                    |
| ------------- | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 样本采集          | `eval/data.py`   | 从种子问题 JSONL 读取问题，调用完整 DataAgent graph，通过自定义 stream 捕获 `generate_sql` 节点的对话样本，并写入 `data/messages.jsonl`。这是当前实现的采集脚本；不是 `grpo/data.py`。                    |
| 离线 rollout 采样 | `llm-request.py` | 读取 messages 中的 user prompt，对每条 prompt 独立采样多条 SQL；调用奖励模块评分，写入带时间戳的 `outputs/rollouts_*.jsonl`。用于采样/奖励分布探测，不是训练脚本的输入。                                      |
| 奖励与安全评估       | `reward.py`      | 从模型输出提取 SQL；限制为单条只读 `SELECT` / `WITH`；执行 `EXPLAIN` 和查询，并按格式、可解释性、执行、结果非空及 gold 结果匹配等维度计算分项奖励。只读校验和超时不能视作完整隔离沙箱。                                          |
| 在线 GRPO 训练    | `train.py`       | 读取 messages 中有效 prompt 和 `expected_rows`；通过 PyTRIO 在线采样同一 prompt 的 completion 组，记录旧策略 logprob；调用奖励模块打分，计算组内相对 advantage，构造训练 datum，更新 LoRA 策略并记录指标/保存权重。 |
| 离线结果分析        | `eval.py`        | 汇总指定 rollouts 的奖励、正确率及采样差异，生成文本报告；它分析的是离线 rollout 文件，不是训练后模型的 held-out 评测。                                                                               |

## 4. 核心流程

### 4.1 样本采集

1. 输入 `eval/questions_seed.jsonl` 或通过 `--questions` 指定的问题 JSONL，每行至少提供 `id`、`query`，可选 `category`、`difficulty` 和 `expected_rows`。
2. `eval/data.py` 调用完整 DataAgent graph。运行时需要主应用依赖的模型和检索/数据库服务可用。
3. 采集器捕获 `generate_sql` 的消息，输出 `data/messages.jsonl`。每条记录包括问题元信息、`messages`、gold（若种子数据提供）、执行状态和采集元数据。
4. 训练依赖 gold 结果作正确性奖励；缺少有效 `expected_rows` 的记录不能提供该训练信号，当前训练读取逻辑会筛除无 gold 样本。

### 4.2 离线采样与奖励分析

1. `llm-request.py` 读取 `data/messages.jsonl` 中的 user prompt 和 `expected_rows`。
2. 每条 prompt 独立请求模型采样 `group_size` 条 SQL；该脚本默认 `group_size=4`，可由 CLI / 环境配置覆盖。样本不串联成多轮 Agent 轨迹。
3. 每条 SQL 交由 `reward.py` 安全检查、`EXPLAIN`、执行和结果比对，记录总分、分项及错误信息。
4. 按 prompt 分组写出 `outputs/rollouts_<时间戳>.jsonl`，包括样本列表及 `score_spread` 等统计。
5. `eval.py` 可对 rollout 文件生成离线分析报告。离线采样结果用于诊断/评估，不会被 `train.py` 直接消费。

### 4.3 在线训练

1. `train.py` 直接读取 `data/messages.jsonl`，选择可训练的 prompt 与 gold。
2. PyTRIO 当前策略针对每个 prompt 在线采样一个 completion group，并取得 token 与旧策略 logprob。
3. `reward.py` 在数据库执行并评分；训练按组计算 `advantage = reward - group_mean`。若组内奖励无差异则无有效相对训练信号，代码按相应逻辑跳过。
4. 将 prompt 区间设为不训练区域，只对 completion token 构造损失输入，使用 PyTRIO importance-sampling/PPO 类 loss 更新 LoRA 参数。
5. 通过 SwanLab（若启用）记录实验指标，并保存训练权重/训练产物。

### 4.4 总体架构图

```mermaid
flowchart LR
    subgraph APP[主应用 / 外部依赖]
        AG[DataAgent LangGraph]
        LLM[模型服务]
        RET[MySQL / ES / Qdrant / Embedding]
        AG <--> LLM
        AG <--> RET
    end

    subgraph GRPO[grpo 子项目]
        Q[questions_seed.jsonl] --> COL[eval/data.py 样本采集]
        AG --> COL
        COL --> MSG[data/messages.jsonl]
        MSG --> REQ[llm-request.py 离线多次采样]
        REQ --> RW[reward.py 安全校验与奖励]
        DB[(MySQL 评估库)] <--> RW
        RW --> ROLL[outputs/rollouts_时间戳.jsonl]
        ROLL --> EVA[eval.py 离线报告]

        MSG --> TR[train.py 在线 GRPO]
        TR <--> PY[PyTRIO 采样 / 训练服务]
        PY --> RW
        TR --> WEIGHT[LoRA 权重]
        TR --> SW[SwanLab 可选]
    end
```

## 5. 当前目录结构

```text
grpo/
├── .env                         # 本地运行配置；不展示或提交密钥
├── .gitignore                   # 当前忽略 outputs/
├── README.md                    # GRPO 方案草案，含规划内容；不应与当前实现混读
├── __init__.py
├── eval.py                      # rollout 离线分析报告
├── eval/
│   ├── data.py                  # 运行 Agent 并采集 generate_sql 样本
│   ├── questions_seed.jsonl     # 种子问题
│   └── logs/                    # 采集日志
├── data/
│   └── messages.jsonl           # 采集后的 prompt / gold 样本
├── llm-request.py               # 离线独立 prompt 多次采样与评分
├── outputs/
│   ├── rollouts*.jsonl          # 离线采样结果
│   └── eval_*.txt               # rollout 分析报告
├── prompt/                      # 提示词相关文件
├── reward.py                    # SQL 安全校验、执行和奖励计算
├── train.py                     # PyTRIO 在线 on-policy GRPO 训练
└── swanlog/                     # SwanLab 本地运行记录
```

目录中还存在 `1.py` 等实验性文件；其用途和是否保留待核实。运行中生成的缓存文件不属于项目设计结构。

## 6. 数据与质量约定

### 6.1 数据数量要求
训练400，验证50，测试50，比例8：1：1


### 6.2 种子数据生成与采集规范

> 本节定义建议的数据建设规范，不代表当前已有自动化种子生成器。当前 `eval/data.py` 负责读取种子问题、运行 Agent 并采集 prompt；难度字段在缺省时按 `category` 映射。

#### 难度梯要求

数据前一半按照 `easy/medium/hard` 约按 `7:2:1` 作为覆盖目标，数据后一半按照 `easy/medium/hard` 约按 `3:4:3` 作为覆盖目标，验证和测试数据也是一样
问题应按 SQL 推理能力分层，避免数据集只覆盖简单单表查询。`category` 使用稳定的受控标签，`difficulty` 建议从类别自动映射，避免人工标注不一致：

| 难度          | 当前类别映射                                                                       | 覆盖能力与出题要求                                                    |
| ----------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------ |
| 🟢 `easy`   | `group_by`、`filter_value`、`count_distinct`；兼容旧类别 `single_agg`、`empty_result` | 单维度汇总、单条件过滤、去重计数。问题语义明确，通常只需单表或简单聚合；覆盖有结果和合法空结果场景。           |
| 🟡 `medium` | `topn`、`relative_time`、`metric`                                              | 分组排序与 `LIMIT`、时间维度关联/相对时间筛选、指标口径理解。题目应明确时间范围、排序方向、并列处理及指标定义。 |
| 🔴 `hard`   | `join_multi`、`ratio`                                                         | 多表 `JOIN`、占比计算、子查询或窗口函数。问题应确实需要关系推理或复杂计算，不应仅为增加 SQL 长度而堆叠语法。 |

未知类别当前会得到空难度，不应猜测归类；新增类别时应同步更新 `eval/data.py` 的映射及本表。数据集应按难度和类别统计覆盖率，并根据验证结果调整配比；
#### 数据多样性要求

数据量和难度比例只是覆盖目标；题目还需覆盖不同查询能力、业务维度、表达方式和结果形态。增加样本时应优先补齐覆盖空缺，不通过重复改写同一问题或机械增加 JOIN 层数来凑数量。

- **能力与类别覆盖：**按 `category` 统计样本量，覆盖单维度聚合、条件过滤、去重计数、Top-N、时间比较/分桶、指标口径、多表关联和占比计算。训练集可按阶段调整难度：前半段 `easy/medium/hard` 约 `7:2:1`，后半段约 `3:4:3`；验证集和测试集都应覆盖各难度及类别，整体比例按既定分层目标控制。类别较少时记录实际数量，不为凑比例制造无效题。
- **业务维度与实体覆盖：**轮换使用订单、客户、商品、地区、日期等 schema 实体，以及客户编号/会员等级、商品编号/品类/品牌、省份/大区、日/月/季度等维度；同时覆盖订单金额、订单笔数、购买件数、平均订单金额等可由当前 schema 支持的指标。对需要维表字段的题目明确关联实体和统计粒度，避免把不同粒度的指标混算或因 JOIN 造成重复计数。
- **查询结构覆盖：**合理组合筛选、分组、聚合、排序、Top-N、时间范围比较、多表关联、子查询/窗口计算和占比等结构。`easy` 以单一核心操作为主；`medium` 增加排序、时间或指标口径判断；`hard` 要求真实的跨表关系或分母/分组推理。结构复杂度应服务于问题语义，而非单纯追求 SQL 更长。
- **问法与约束覆盖：**变化自然语言表达和信息组织方式，包括直接问句、任务指令、先限定范围再询问、同时要求多个明确字段等；覆盖明确的时间边界、比较方向、Top-N 数量、并列排序规则和指标定义。改写不得改变问题语义，也不得依赖未说明的业务常识、隐含默认时间或模糊同义指标。
- **结果与边界覆盖：**覆盖单行/多行、单列/多列、排序结果、合法空结果，以及数据中存在的边界值和不同取值。空结果必须是问题条件在固定数据快照下确实无匹配，而不是 SQL 错误、缺失数据或不清楚的表达；数值精度、日期范围和空值口径应可复核。
- **去重与数据切分：**除文本完全重复外，还要按参考 SQL、涉及表与字段、筛选条件、分组粒度和预期结果检查逻辑近重复。先按问题族/模板/业务实体去重，再划分训练、验证、测试集；同一模板的轻微改写、同一实体组合或可互相推导的题目不应跨集合泄漏。验证和测试集应独立保留，不能因训练效果反复调题后仍将其当作未见测试集。
- **覆盖审计：**生成和每次迭代后输出按 split、难度、类别、实体/维度、查询结构及结果形态的数量统计，并抽查占比过高或缺失的组合。发现薄弱类别时优先针对性补题；每个新增题目仍须通过 schema 可表达性检查、参考 SQL 执行、`expected_rows` 复核及人工审核。


#### 单条种子样本要求

- 每条样本应对应一个可判定、范围清晰的自然语言问题；避免歧义、缺少必要条件或依赖隐含业务常识。
- 为每条问题标注唯一 `id`、`category`；显式填写 `difficulty` 时须与类别映射一致。建议同时记录 `source`、`review_status` 或数据集版本，便于追踪生成和审核过程（这些是建议字段，当前采集脚本不强制要求）。
- 必须准备可信的 `expected_rows` 作为结果集 gold。建议由审核后的参考 SQL 在隔离测试数据库执行得到，并人工复核口径、列含义、行数和空结果语义；不得仅用待训练模型的输出充当 gold。
- 参考 SQL 可作为数据制作/审计字段保存在种子集，但当前 `eval/data.py` 不要求该字段，也不会把它作为训练消息的必需字段；训练正确性奖励实际使用 `expected_rows`。
- 同一能力可以编写语义等价的多种问法；去重时同时检查文本近似重复和 gold/查询逻辑重复，避免少数模板被过度采样。
- 如用 LLM 辅助生成问题，只能作为草稿来源；需经过 schema/业务口径核对、参考 SQL 执行验证和人工审核后再纳入正式种子集。

建议的种子 JSONL 记录示例（`reference_sql`、`source`、`review_status` 为可选审计字段）：

```json
{"id":"q_easy_0001","category":"group_by","difficulty":"easy","query":"按商品类别统计订单数量。","reference_sql":"SELECT ...","expected_rows":[["食品",12],["日用品",8]],"source":"人工编写","review_status":"approved"}
```

#### 采集与入集检查

1. 先校验种子 JSONL 每行可解析，`id` 唯一，`query` 非空，类别合法，难度映射一致；正式训练集要求 `expected_rows` 存在且符合行数组格式。允许用于采集调试的无 gold 样本，但应与训练数据明确分开。
2. 将参考 SQL 在隔离测试数据库执行并冻结 `expected_rows`；确认只读账号、数据快照/版本与业务口径一致。
3. 运行 `uv run -m grpo.eval.data --questions grpo/eval/questions_seed.jsonl` 采集 Agent 的 `generate_sql` prompt；按 `status` 检查失败记录，确保 `id`、问题、messages 和 gold 对齐。
4. 采集后统计总量、类别/难度分布、成功率、gold 覆盖率、重复率和不同难度的可执行/正确率；失败、重复或 gold 不可靠的记录修复或隔离，不直接进入训练集。
5. 固化数据集版本或哈希及测试库快照标识；划分训练/验证/测试数据时按问题或业务实体去重后切分，避免同一模板/实体泄漏到多个集合。

### 6.2 数据集覆盖与课程安排

- 数据构造是 Agent RL 的核心工作之一；算法本身不能弥补 prompt 覆盖不足、gold 错误或奖励不可验证造成的上限问题。
- 除 easy/medium/hard 外，还应覆盖不同 SQL 能力（聚合、过滤、排序、时间、指标、多表关系、比率）、业务实体和问题表达方式。建议定期做类别统计与 prompt 聚类，发现模板扎堆或能力空缺。
- 可采用由易到难的课程安排：启动阶段以 easy 为主，并保留一定比例 medium/hard；模型和奖励信号稳定后逐步增加复杂题。参考起始比例可用 easy/medium/hard = 70%/20%/10%，后续逐步向 30%/40%/30% 调整。它只是待实验验证的初始策略，不是固定规则；应以分层验证集表现和组内奖励差异调整。
- 每个训练 batch 尽量包含成功与失败 rollout，使同一 prompt 的组内奖励有区分度。若全部 rollout 都失败或都得到同分，组内 advantage 为零或缺乏有效信号；应分析难度、模型能力、奖励故障及采样多样性，而不是单纯盲目增加训练步数。

### 6.3 Reward 与算法工程决策

- **先有可验证的主奖励，再考虑 shaping。**对当前 Text-to-SQL，结果集与 `expected_rows` 的匹配是主要任务信号；格式、`EXPLAIN`、执行成功和非空结果属于辅助信号。辅助奖励权重应显著低于正确性主奖励，避免模型通过满足容易的格式/执行条件、却不完成业务问题来优化奖励。
- 当前 `reward.py` 已实现格式、EXPLAIN、执行、非空和结果正确性分项；目前并未看到训练侧 KL 惩罚或 entropy bonus 的实现。若未来发现策略偏移过快或过早失去探索，可通过实验评估 KL 约束/目标 KL 动态调节或逐步衰减的 entropy bonus；不应未经验证直接加项。KL 系数过高会压制学习，过低可能增加策略漂移或 reward hacking 风险。
- 当前训练使用 PyTRIO `loss_fn="ppo"`，配置 clip 区间；代码注释中的 `importance_sampling` 调用并非当前生效路径。PPO/GRPO 选择应基于现有实现、可观测性和实验结果，不把某算法宣称为普遍效果更优。Agent 场景的主要工程风险还包括 rollout 速度、奖励信号质量和环境一致性。
- 当前奖励是 SQL 结果验证的 outcome 及过程门槛分项，不是训练好的 PRM。若扩展为多步 Agent 轨迹，只有在能可靠标注中间步骤质量、并验证不会鼓励跳步时，才考虑引入过程奖励模型或 step reward。
- 若未来奖励出现极端长尾或异常值，可先检查 SQL 执行错误、gold 和奖励分布；必要时评估 reward clipping/normalization，并监测裁剪前后分布，防止掩盖数据或环境故障。当前实现不应默认假设已做这些处理。

#### 6.3.1 warning 门禁（方案 A）：execution 分只在「无 warning」时给

**背景问题：warning ≠ error，类型错误的 SQL 仍能「执行成功」并拿 execution 分。**

MySQL 的 warning（如 `Truncated incorrect DOUBLE value: '2025Q1'`、`Incorrect datetime value: '2025'`）不是异常，不会触发 `try/except`；SQL 依然 `execute_ok=True`。于是模型生成的「类型错误但语法合法」的 SQL 能稳定拿到 execution 分，形成 reward hacking——典型写法：

```sql
-- 会逐行刷 warning（Truncated incorrect DOUBLE value），但仍执行成功：
CAST(f.date_id AS DOUBLE) = CAST(CONCAT(dd.year, dd.quarter) AS DOUBLE)
```

`CONCAT('2025', 'Q1') = '2025Q1'` 无法转成 double，每扫描一行刷一条 warning（`fact_order` 有 200+ 行就刷 200+ 条），但 SQL 本身执行成功。

**方案 A 决策：把「能执行」收紧为「干净执行」。** `reward.py` 执行成功后查询 `SHOW WARNINGS`，只要有任何 warning，execution 分直接清零（不设独立 warning 加分项，避免模型学会「无 warning 但答非所问」的新空子）。逻辑：

```python
# 执行成功后，在 rollback 前用同一 session 查 warning
warning_rows = await session.execute(text("SHOW WARNINGS"))
result.has_warning = bool(warning_rows.fetchall())
if result.has_warning:
    components["execution"] = 0.0   # 有 warning：execution 分清零（硬门禁）
else:
    components["execution"] = cfg.execution_score
```

**分工约定**：warning 只影响 `execution` 分，不影响 `correctness` 分——`correctness` 只看「执行结果与 gold 是否一致」，结果碰巧对但实现脏的 SQL 不因 warning 扣正确分；warning 归 execution 管。`RewardResult` 新增 `has_warning` 字段，便于后续监控「脏 SQL 比例」。

**正确写法对照**（避免类型转换类 warning）：

```sql
-- 错误（刷 warning）：CAST 硬转类型比较
WHERE CAST(f.date_id AS DOUBLE) = CAST(CONCAT(dd.year, dd.quarter) AS DOUBLE)
-- 正确：直接用 dim_date 的 year / quarter 字段过滤
WHERE dd.year = 2025 AND dd.quarter = 'Q1'
-- 或（不用 dim_date，直接用 date_id 整数范围）
WHERE f.date_id >= 20250101 AND f.date_id < 20250401
```

> 注意区分：`CAST(20250101 AS DATE)` 不刷 warning（整数 `20250101` 是合法 YYYYMMDD，能正确解析）；真正刷 `Incorrect datetime value` 的是 `STR_TO_DATE('2025', '%Y')` 这类字符串解析。`2025-01-01`（无引号）则是算术表达式 `2025-1-1=2023`，静默算错且无 warning，属于另一类隐患。

#### 6.3.2 loss 可以为负，且「越负越好」

GRPO/PPO 类（`loss_fn="ppo"` / `importance_sampling`）的 loss 语义与监督学习的交叉熵 loss 不同，**loss 越负 = 模型当前给「高 advantage（比组内平均更好）的回答」的概率越高**
**出现负数不是错误**：

- 监督学习（SFT）的交叉熵 loss ≥ 0，越小越好；但 PPO/GRPO 目标是**最大化「优势 × log 概率」**，框架惯例「最小化 loss」会把它取负，即 `loss ≈ -Σ(advantage × logprob)`。
- 当某 token 的 advantage 为正、且模型给它较高概率时，`advantage × logprob > 0`，取负后 loss < 0。因此 **loss 越负，代表策略越偏向高 advantage 的回答**，方向越对——`-100` 比 `-10` 好。

日志里的两个量含义不同，不要混用：

| 指标 | 含义 | 比较时注意 |
|---|---|---|
| `trainer/loss_sum` | 整个 batch 所有 token 的 loss 总和 | 受 token 数量影响大，不同 batch 不可直接比绝对值 |
| `trainer/loss_mean` | `loss_sum / token_count` | 排除 token 数量差异，更适合跨 step 比较趋势 |

**关键前提**：loss 更负只在「reward 信号干净」时才有意义。若 reward 本身有噪声（如 reward hacking：能执行但答错也拿 execution 分、组内奖励无差异导致 degenerate 高），loss 越负反而可能是「更高效地拟合噪声/钻空子」。判断标准应回归 reward 与 degenerate 比例，而不是只看 loss 负号。

### 6.4 环境、Rollout 与规模规划

- 每条 SQL rollout 的奖励依赖同一套稳定、可重置/可复现的数据状态。应固定并记录测试数据库快照、schema、参考结果和权限；对有写副作用的工具/环境必须隔离或重置。当前 SQL 奖励强调只读查询，但应用侧安全仍由隔离测试库和只读账号兜底。
- rollout 采样和 PyTRIO 参数更新可在系统设计上解耦并行化，但必须保证采样策略版本与训练更新顺序清晰，避免把旧策略样本误认为当前 on-policy rollout。当前 `train.py` 每步先用当前策略采样，再评分和更新，未实现跨 step rollout/training overlap。
- 当前 `llm-request.py` 对离线 prompt 采样可配置并发；训练侧按 batch 处理 prompt。扩展并发前应分别压测模型采样、数据库评分和训练服务吞吐，设置限流、超时、重试和资源隔离；推理 GPU 与训练 GPU 的资源调度冲突也需单独规划。
- 数据和算力规模应按任务难度、上下文长度、rollout 数及轨迹长度估算，不直接照搬通用 7B Agent RL 经验值。外部经验中的“数千至数万 prompt、每 prompt 8–32 rollout、数百至数千训练步”等只能作为容量规划参考，不是当前 4B Text-to-SQL 项目的验收门槛。应先用小样本验证奖励可用性、成功率和 rollout 成本，再逐步扩规模。

## 7. 模型评估

模型评估用于在训练前建立基线、在训练后验证泛化效果，回答「模型到底会不会做这道 SQL 题」。它独立于训练过程中的 reward 监控（见 6.3），是 held-out 数据的确定性评测。

### 7.1 评估目标与指标

Text-to-SQL 的「正确性」以结果集是否与 `expected_rows` 一致判定（即 `result_correct`），本质是确定性判对错。据此区分两种互补指标：

| 指标 | 定义 | 回答的问题 | 采样方式 |
|---|---|---|---|
| **pass@1（贪心正确率）** | 每题采 1 条，`result_correct` 为 True 的比例 | 模型「最优答案」稳不稳 | 每题采 1 条，`temperature=0` |
| **pass@k** | 每题独立采 k 条，只要有 1 条正确即算通过的比例 | 模型「探索后」能不能找到对的 SQL | 每题采 k 条，`temperature>0` |

- **主对比指标用 pass@1**：零采样噪声，最干净地反映「训练后是否真的变好」。
- **pass@k 作辅助参考**：反映模型的探索/搜索能力，但带采样方差，需配合固定 seed 控制。

### 7.2 采样参数约定

两类指标的采样参数要求相反，不能混用：

| 指标 | temperature | top_p | seed | 说明 |
|---|---|---|---|---|
| pass@k | `0.8` | `1.0` | `42`（固定） | 需要多样性；`temperature=0` 会让 k 条全相同、退化为 pass@1 |
| pass@1（贪心） | `0` | `1.0` | 无所谓（贪心确定） | 贪心解码每步取 argmax，本身确定，seed 不生效 |

关键约定：

- **pass@k 必须 `temperature>0`**：pass@k 的定义是从模型独立采样 k 条、只要有一条正确即算通过，天然假设随机采样；压到 0 就失去意义。
- **前后对比误差靠「固定 seed + 大样本量 + 适中温度」控制，而非压温度**：`temperature=0.8` + 固定 `seed=42` 时，同 prompt、同参数下两次评估可复现，唯一变量是模型权重——这正是前后对比要隔离的东西。注意固定 seed 只能保证同一模型版本/部署下可复现，跨版本仍可能漂移。
- PyTRIO 侧评估采样用 `trio.SamplingParams(..., seed=config.seed)` 固定随机种子；训练采样不固定 seed（训练本就需要随机探索）。
- **⚠️ 实测坑：pass@k 的多样性不一定由 seed 保证**（见 7.4 实测）。当前 `llm-request.py` 的 `build_llm()` 里 seed 行已被注释、`sample_one()` 也未按 `sample_index` 设不同 seed，即「未显式控制 seed」。但实测发现：**即便 `temperature=0.8`，训练后模型对简单题的输出分布已高度尖锐，8 次采样仍然全同**（见 7.4 的「采样重复实测」）。这提示 pass@k 失真未必是 seed bug，更可能是模型收敛后贪心化、采样多样性坍缩；要真实测量 pass@k，需在采样侧保证同 prompt 的 k 条用不同 seed，并单独统计「k 条唯一数」作为多样性健康度。

### 7.3 评估数据与流程

- 用独立的 held-out 数据集（测试集，建议按 6.1 的 8:1:1 切分保留 50 条），不得用训练集自身评估，避免过拟合假象。
- 训练前跑一次得到 baseline，训练后跑一次对比，两次使用**相同**数据集、相同采样参数、相同 seed。
- 评估结果按难度（easy/medium/hard）和类别分层统计，避免只看整体正确率掩盖某类短板。
- 训练后评估必须加载训练保存的 LoRA 权重（`save_weights_for_sampler` 或 best 权重），而不是基座模型。

### 7.4 实测评估结果（2026-12-03）

用同一套 49 题测试集（test-messages.jsonl，1 题无 gold 排除在分母外）对 GRPO 训练前后、以及训练过程中的中间 checkpoint 各评估一次，采样 group_size=8：

| 指标     | GRPO 前（baseline） | 训练中（中间 step） | GRPO 后           | 变化（前→后）          |
| ------ | ---------------- | ---------------- | ---------------- | ---------------- |
| pass@1 | 38.78% (19/49)   | 57.14% (28/49)   | 77.55% (38/49)   | **+38.77pt（翻倍）** |
| pass@8 | 59.18% (29/49)   | 79.59% (39/49)   | 79.59% (39/49)   | +20.41pt         |
| 逐样本正确率 | 36.73% (144/392) | 56.63% (222/392) | 74.49% (292/392) | +37.76pt         |

数据来源：`outputs/grpo前评估结果.txt`、`outputs/grpo中评估结果-中间step.txt`、`outputs/grpo后评估结果.txt`。

![GRPO 训练前中后评估对比](docs/eval_before_after.svg)

**解读与注意事项**：

- pass@1 从 38.78%（baseline）→ 57.14%（中间 step）→ 77.55%（训练后）**单调爬升**，训练后模型在「最优答案」上的确定性正确率大幅提升，说明 GRPO 在 Text-to-SQL 正确性上产生了显著正向效果，且中间 checkpoint 已体现「越训越好」的正确率曲线（对比此前 45/60 步「越训越差」的 reward hacking 版本，见第 9 节）。
- **pass@8 在中间 step 就已达 79.59% 并保持到训练后**（29/49→39/49 在中间 step 一步到位），而 pass@1 仍在持续提升，说明「探索后能否找到正确 SQL」先收敛、「贪心最优答案」随后跟进，符合 GRPO 组内相对优势的收敛路径。
- **⚠️ pass@8 已实测确认失真，不可信**（采样重复坐实，详见下段）。pass@1 与 pass@8 的差距显著缩小（前：38.78% vs 59.18%，差 20.4pt；后：77.55% vs 79.59%，差 2.04pt）——这既是「贪心正确率提升」的正面信号，也提示**采样多样性坍缩**：同 prompt 的 8 条采样大量重复，导致 pass@8 逼近 pass@1、失去「探索」意义。
- **采样重复实测（2026-12-04 坐实）**：对评估所用的 8 条采样逐一去重统计，训练后权重（`Text2sql-Agent-Grpo`，`test-messages_20261203_210401.jsonl`）49 题中 **22 题 8 条采样完全重复（唯一数=1）、22 题部分重复、仅 5 题 8 条全不同**，即 44/49 题存在重复；ckpt-45 权重（`test-messages_20261204_111106.jsonl`）仅 3 题全同、27 题 8 条全不同。**根因不是固定 seed**（`llm-request.py` 的 seed 行已注释、未显式设 seed），而是**训练越久模型输出分布越尖锐、贪心化越强**——`temperature=0.8` 下对简单题（如 `WHERE product_id='P011'`）仍采 8 次同一条。因此训练后权重的 pass@8 在重复题上退化为 pass@1，**「pass@8=79.59%」并未真实反映探索能力**，跨权重对比 pass@8 时须先校验「k 条唯一数」。真实测 pass@k 需：同 prompt 的 k 条用不同 seed（`base_seed + sample_index`）+ 统计并报告唯一数分布。
- 训练后仍有 10 题 pass@8=0（0/8 全错），集中在「多表关联 + 时间区间 + 占比/百分比」「GMV/AOV 复合指标」等较难题型，是后续提升重点。
- 该结果建立在当前 reward 权重（correctness 1.0 主导、warning 门禁）与训练配置之上；不同配置需重新评估，不可直接外推。

### 7.5 训练过程监控指标（SwanLab）

训练侧通过 SwanLab 记录每步指标（数据来源：`swanlog/run-20261203_195223-6c031199`，共 78 步 = 1 epoch × 400 题 ÷ batch 5）。**判断训练好坏看 `reward`↑ 与 `frac_degenerate`↓，不盯 loss 的涨跌**（loss 语义见 6.3.2）。

核心指标曲线（step 0 → 78）：

| 指标 | 首段（step 0~5） | 末段（step 73~78） | 全程范围 | 解读 |
|---|---|---|---|---|
| `reward` | 0.028 → 0.258 | 0.98 → 1.29（峰值 1.60） | 0.028 ~ 1.60，均值 0.97 | **持续上升**，模型逐步学会拿 correctness 分 |
| `frac_degenerate` | 20% → 0% | 50% ~ 80% | 0% ~ 100%，均值 34.8% | 中段稳定在低位，后期又抬升（见下） |
| `datums` | 32 → 40 | 8 ~ 16 | 0 ~ 40，均值 25.9 | 有效更新样本数，随 degenerate 变化 |
| `trainer/loss_mean` | 0.003 → 0.032 | 0.001 ~ 0.124 | -0.007 ~ 0.252 | 震荡，正负跳变，**不可当 SFT loss 看单调** |
| `trainer/token_count` | 6.4w → 6.6w | 0.95w ~ 4w | 5k ~ 8.5w | 随 SQL 长度波动 |

![GRPO 训练过程监控曲线](docs/train_monitor.svg)

**关键观察**：

- **reward 从 0.028 稳步爬到 1.6（满分）**，是训练有效的最直接证据——模型从「只拿 format/execution 分」进步到「能拿 correctness 满分」，与 7.4 的 pass@1 翻倍相互印证。
- **`frac_degenerate` 后期又抬升到 50%~80%**：随着模型学会生成高质量 SQL，组内 8 条采样 reward 趋于一致（都接近满分），advantage 归零、组被跳过。这与「前期 degenerate 高（信号差）」性质不同——后期是「已收敛、缺少相对信号」，提示 group_size 或温度可再调以维持探索。
- loss 全程正负震荡（loss_sum 从 -312 到 +3878），印证 6.3.2：GRPO/PPO loss 无单调趋势，趋势判断应回归 reward 与 degenerate。

## 8. 开发与运行规范

### 已观察到的约定

- 从仓库根目录使用 `uv run` 执行脚本，确保 `app` 与 `grpo` 可按项目导入路径解析。
- 配置从 `grpo/.env` 和 CLI 参数读取；CLI 通常用于覆盖输入、输出、采样数量、并发和训练超参。
- 数据文件使用 UTF-8 JSONL；输出目录由脚本创建，rollout 文件默认带时间戳以免覆盖。
- 采集尽量复用现有 Agent graph；采集脚本对 LLM 节点模型的替换是运行期注入，不修改主应用节点实现。
- 不要提交密钥、数据库连接串或包含敏感业务数据的样本/日志；当前 `grpo/.gitignore` 仅忽略 `outputs/`，需要进一步检查实际数据和本地日志的版本控制策略。

### 运行安全要求（必须）

- `train.py` 和 `llm-request.py` 调用奖励模块执行模型生成的 SQL 时，必须连接**隔离的测试数据库**，不得直接连接生产库或可写业务库。
- 数据库连接必须使用**只读、最小权限账号**；权限应由数据库端强制限制，而不能只依赖 `reward.py` 的 SQL 文本校验。
- 测试数据库应使用可控的脱敏/合成数据，并设置查询超时、结果行数上限及必要的资源限制；执行风险不可接受时，应使用额外的数据库或容器级沙箱。
- 当前运行配置是否已满足上述要求：**待核实**。运行前需确认 `GRPO_DB_URL` 或主项目 DW 配置最终指向隔离测试库，并验证对应账号权限。

### 建议补充的规范

- 固定数据 schema 和版本号，对输入做必填字段、JSONL 合法性、gold 类型/覆盖率及 SQL 可执行性预检；训练前输出可训练样本数和跳过原因。
- 为随机种子、模型名/版本、提示词版本、奖励权重、数据集哈希、训练配置和代码版本建立统一 run manifest，确保实验可复现。
- 统一 `grpo/.env.example` 与配置校验；禁止在日志、rollout 或异常中写入凭据。
- 在上述运行安全要求基础上，进一步明确查询并发限制、测试数据刷新及隔离策略。
- 建立训练后固定验证集和基线对比，跟踪结果集准确率、可执行率、格式合规率及不同难度分层表现。
- 给奖励比较、SQL 校验、JSONL schema、group advantage 计算和异常路径补充自动化测试；完善 `.gitignore`，管理数据和训练产物。

## 9. 关键约束与风险

- **离线采样与训练的语义不同**：前者是 LangChain 客户端独立生成并落盘；后者是 PyTRIO 当前策略现场采样并拿 logprob 的 on-policy 更新。不能将离线 rollout 当作现有训练数据管线。
- **奖励有效性依赖 gold**：`expected_rows` 缺失或不准确会削弱/污染正确性奖励；结果集正确性不等同于 SQL 字符串完全相同。
- **数据库执行风险**：只读 SQL 规则、`EXPLAIN`、超时和结果行数限制属于防护措施，不构成操作系统/数据库级完整沙箱；权限、资源隔离需在基础设施侧落实。
- **模型与数据配置需可追溯**：代码默认值不保证等于实际运行参数，需结合 `.env`、CLI 和实验记录核实具体 run。
- **训练后验收尚不完整**：当前 `eval.py` 面向离线 rollouts；不能据此声称已经评估训练后模型的泛化效果。
- **reward hacking 风险（越训越差）**：若 execution/explain 等过程分权重过高、correctness 不主导，模型会学会「生成能执行但类型乱来/答非所问」的 SQL 来稳定拿过程分，正确率随训练步数先升后崩。实测同一 49 题 × 8 采样评估下：baseline pass@1=38.78%，checkpoint-45 步升到 44.90%，继续训到 60 步崩到 28.57%（比 baseline 还低）。需用 checkpoint 定期评估监控正确率曲线，发现「越训越差」立即停训回滚 best 权重。
- **warning ≠ error 的评估盲区**：MySQL 的 warning（类型转换等）不抛异常、不触发 `try/except`，SQL 仍被判定「执行成功」。若评分只判 `execute_ok` 而不查 warning，类型错误但能执行的 SQL 会白拿 execution 分。方案 A 已通过 `SHOW WARNINGS` 门禁修复（见 6.3.1），但需实测验证 `SHOW WARNINGS` 与执行 SQL 是否在**同一连接**上（连接池切换会导致 warning 丢失、门禁失效）。

## 10. 改进建议与待核实项

### 改进建议

1. 将现有链路整理成显式阶段：数据构建与校验 → 离线基线/多样性探测 → 在线训练 → 训练后固定验证 → 权重导出/部署验收。
2. 为离线探测和在线训练共用一份具版本的奖励配置及 schema，避免奖励权重、超时等参数定义分叉。
3. 把训练输出、配置、数据快照和日志按 run id 归档，并记录失败/跳过样本统计。
4. 增加安全的 SQL 执行隔离，以及独立 held-out 数据集和 SQL 结果匹配评测。
5. 将临时脚本、缓存、业务数据和生成产物从源码目录中区分，规范清理与忽略策略。

### 待核实

- 当前实际训练服务部署位置、PyTRIO 端点/资源配置、GPU 型号与显存，以及训练产物的持久化路径。
- 种子数据中 `expected_rows` 的来源、覆盖率、审核流程和是否代表可靠 gold；当前运行数据量与去重策略。
- 生产或实验用数据库是否为隔离测试库、执行账号权限、MySQL 超时/只读事务策略是否由服务器端强制执行。
- 实际线上采样/训练使用的模型版本、参数和奖励权重，应从有效环境变量、命令行及 SwanLab 运行记录确认；本文不记录 `.env` 私密值。
- `1.py`、`prompt/提示词`、本地日志和训练 checkpoint 的用途、保留策略及纳入版本管理的边界。
- 训练后的模型如何加载、评测、发布及回滚；是否已有未纳入当前 `grpo/` 的外部流程。
- warning 门禁（方案 A）是否真正生效：需喂一条 `CAST(CONCAT(year, quarter) AS DOUBLE)` 之类的脏 SQL 给 `evaluate_sql`，确认 `has_warning=True` 且 `execution=0`；并确认 `SHOW WARNINGS` 与执行 SQL 走在同一连接上（连接池切换会导致 warning 丢失，使门禁静默失效）。
