# 读到“因此提前采购”，还需要看哪几段

只读“因此我们适当提前采购。”无法知道原因。前文提到供应商提高报价，后文又说需求不稳定。提取模型可以借两段上下文理解这句话，再请求查“库存”。评估模型读到获准的附注后，仍须分开考虑涨价、备货和需求。这四段文字只有中间一句进入本次逐项评估。看了更多原文不会凭空增加独立证据数量。

## 亲自跑一次

在 AgentX 根目录用 Python 3.12 和 uv 0.11.32。首次安装锁定依赖后，下面的演示无需网络、模型账户、DataX 或外部数据库。

```sh
uv sync --locked
uv run --locked --offline python tests/reading_walkthrough.py
```

```text
extract.v2 main before after
assess.v2 main before after note
原句 因此我们适当提前采购。
联读 before after note
证据 1 评估 2
```

[示例](../tests/reading_walkthrough.py)使用合成段落、脚本回答和 SQLite 内存库。把 `note` 从 `policy.passages` 的许可列表去掉，补读“库存”就找不到那条附注。脚本结束时释放数据库。脚本只验证程序行为，模型如何判断由另行获准的真实回归核实。

## 从输入到保存

```mermaid
flowchart TD
    A[选定主材料与额外许可] --> B[复核来源和两个时间边界]
    B --> C[取连续邻段并校验指定表格]
    C --> D[提取主段原句和补读请求]
    D --> E[核对原句和限定范围]
    E --> F[有限补读与历史原文选择]
    F --> G[逐项评估并标出联读依据]
    G --> H[核对冲突引用和表格配对]
    H --> I[短事务追加后回读]
    E -->|无候选且无其他主证据| J[只记缺口]
    J --> I
```

实际入口依次是 `PackageReader.selected`、`EvidenceService.register`、`Reading`、`extract`、`assess`、`Journal._save`、`Journal.history`。本地演示由 `FakeReader` 提供短段，正式研究读冻结包。[操作说明](STUDY.md)给出本机实验的单独授权、命令与文件位置。

- `Review.incoming` 为新材料，`recall` 明确选出需要逐项重评的旧证据。研究计划合计最多八个主引用与两个假设。旧证据保留身份，新的评估版本只追加。
- `Review.reading` 启用 v2。`passages` 最多许可 24 个段落，`history` 最多许可 32 个旧证据，选入的辅助历史最多四条，默认三条。主引用、段落、历史和整组表格的引用不允许相交。许可只表示允许候选，实际进入每次调用的引用看 `Attempt.context`。
- 报告同时满足事后重建的 `cutoff` 和本地可见的 `as_of`。主项与补读都要复验权限、主体、时间、质量和快照。已承诺的依赖无法重验时中止。候选辅助项没有发送权限时标为 `denied` 并跳过。评估前、模型返回后和读库导出时重新核对，不能换文件沿用旧引用。
- 表格先整组扣预算。邻段、补读和历史共用余量，历史有名额时先保留余量的三分之一。默认额外 9000 字节，最大 12000，按单个辅助对象或整张表的紧凑 JSON 字节数计，`sent_bytes` 表示本批选材的扣减，标题记录整组表格的扣减。重复发送、容器和外层转义不在此子预算内。每次请求还要满足包含指令、数据和 Schema 的独立 32000 字节上限。调用回执单独记录真实 Token。
- `extract.v2` 只读新主段和邻段，看不到假设、旧评估或表格。每个主段至多提出一个短请求，最多两个主段。可要求上一段、下一段，或用至多 24 字的关键词匹配获准的同文档章节标题或原文。程序只做一次字面查找，不执行生成的命令，不跨文件，不追加模型轮次。缺口不会因为查到相似文字而自动成为证据。没有评估对象时记 `no_assessment`。
- `assess.v2` 只评主证据与假设的组合。`also` 必须指向另外给过的材料，`conflicts` 允许引用辅助原文。记录中 `Evidence.basis` 与 `Assessment.basis` 分别对应提取和判断的联读依据。表格只可整组使用。辅助历史只送原始观测或原文，不送旧观点。显式重评另有 `previous`，保留方向、版本和复核标记。

## 为什么不只选最近或最像的旧材料

[Reading.recall](../src/agentx/evidence/reading.py) 从同一研究中当前仍有效、同一假设版本的最新判断取方向。显式重评的旧材料已经占有一部分方向。以下为排序关键部分的删节。

```python
covered = {s for ref in self.review.recall for s in _signs(self._current(ref))}
# 优先填还没有覆盖的方向，再检查同一假设的反面
bool({d for _, d in c.signs} - {d for _, d in covered})
any(h == prior and d != sign for h, d in c.signs - covered for prior, sign in covered)
```

若已有假设甲的支持证据，假设乙的另一条支持证据不能抢走唯一的反例名额。再比较已记录的冲突、与主项相同的指标、中文相邻双字的重合数和假设覆盖，最终按引用稳定排序。方向只辅助选材。该策略依赖旧判断，可能遗漏当时被错分的材料，双字重合也不能解决同义表达。不同位置即使同属一份报告，也可能需要对照。按已确认的同源位置与版本去重，不把同一报告的不同位置当作独立消息源。

`Receipt.reading.steps` 保存每个候选的选择与排除原因。例如 `new_direction` 表示补齐方向，`counterpoint` 表示同一假设的反面，`slot_limit` 和 `byte_limit` 表示预算限制。`not_granted` 没有额外许可，`not_visible` 在本次可见历史中找不到，`inactive` 已失效，`review_due` 没有无需复核的对应判断。新事件触及旧判断的任一输入时，连带旧判断也需要复核。过期方向不会因其他假设的存在而重新计入。

## 防止“数值配错行”

[财务检查](../src/agentx/study/finance.py)在应用层严格核对已知交换版本的合并报表、指标标签、累计或期末、单位、报告期和血缘。指定现金流比较的 `reading.table` 必须给出 `title`、`unit`、`columns`、按顺序的 `rows` 和可选 `notes`。暂只接受元计价的两期合并现金流量表，针对采购支付和经营净现两行核对。程序比对净额所在行列与原始金额和同比的血缘，用 Decimal 重算两行各自的本期减上期。指定跨栏说明时，检查两侧是否确实拆开了同一个科目，中间行是否与原表相同，金额、方向和单位能否按所示精度对上。原始片段逐条保留，不拼接成新的可引用原句。

[合成例子](../tests/test_study_reading.py)中的采购支付从 3.2 亿元变成 4.2 亿元，经营净现从 1.5 亿元变成 1.2 亿元。两行的差额分别为正一亿元和负三千万元。模型收到原表及未标行名的两个差额，必须按引用、原始行名、差额配对。交换两行会触发业务拒绝。结果正确只证明这两行的配对，不能证明采购变化单独导致了净额变化。模型解释人工复核，陌生表头、别的单位或未经核实的说明结构拒收。

## 权限、存储和仍有的限制

- `_overreach` 针对解释、局限和问题拦截明显越界，例如“公司没有披露”。“当前材料没有提到”和“不能据此断言公司未披露”可以通过。规则没有穷尽否定句，复杂转述可能误拒或漏检。它不改原文，也不能保证模型利用了所有上下文。引用真实、结论正确、解释充分要分别核查。
- 结构化响应可通过 [Source.field](../src/agentx/evidence/materials.py) 携带提供方、数据集、指标定义版本、合并口径、期间口径、原单位和响应字段指针。`snapshot` 为原响应 SHA-256，`revision` 表示版本，`Fact.lineage` 保留派生输入。必须有采集、可用和发布时间，不编造页码或精确披露钟点。适配器负责核对响应和映射，程序固定收到的投影。只验过离线合成适配器，没有连接外部财务接口或冻结新跨项目协议。
- `evidence_calls` 先写调用意图再写回执。`evidence_batches` 保存计划、摘要、来源锁定信息和选择记录。`evidence_entries`、`evidence_assessments` 保存证据及版本化判断，三张业务表在一个短事务内提交。模型等待不占事务。校验失败仍保留调用成本，未确认批次不得盲重试。各批次重新从获准来源按指纹读取辅助片段，导出 `result.json` 的 `auxiliary` 和报告，记录失效后不能凭旧引用绕过读权限。
- 不带 `reading` 的旧记录按原结构还原，额外字段缺省时省略，v1 指纹不变。新增运行共用同一个私有目录，最多 12 次，重试也占名额。该限制不能防止人为更换目录。没有自动检索循环、长期记忆、研究档案、计划器或自动研究结论。

建议先读 [reading_walkthrough.py](../tests/reading_walkthrough.py) 观察输入，再读 [service.py](../src/agentx/evidence/service.py) 的 `_run` 看权限和事务，接着看 [reading.py](../src/agentx/evidence/reading.py) 的 `_neighbors` 和 `recall`、[reasoning.py](../src/agentx/evidence/reasoning.py) 的 `_reading_assess`，最后在 [finance.py](../src/agentx/study/finance.py) 对照 `check_cash_table` 的逐行验算。
