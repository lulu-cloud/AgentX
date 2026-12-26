# 促销带来补库，利润会改善吗

本页保留第三轮合成示例及 HTTP 适配器的独立授权要求。第四轮限定使用已有 Codex 订阅，见[本机研究实验](STUDY.md)。

在青岚包装的模拟一季报中，第 7 页第 3 段说“经销商补库订单增加，但主要来自折价促销，新单毛利率低于常规订单。”如果研究员只看到逗号前面，可能对盈利也过于乐观。这次练习让程序核对整段原话，让模型分别解释它对需求和盈利意味着什么。

## 调用前先分清输入和判断

|对象|本例|谁负责|
|---|---|---|
|Data|财报段落、原始行业统计|数据提供方保留原件、定位和版本|
|Fact|既定口径的行业库存同比 −12%|提供方确认口径和数值。应用端核对单位、时间、许可和血缘|
|Evidence|选中的补库原话、库存指标及各自来源|Evidence 保存依据。解释另列，不能替代原句|
|Hypothesis|H1 行业需求正在复苏。H2 未来两个季度公司的盈利能力将改善。|本例由调用方提供固定假设版本|
|Assessment|补库材料支持 H1，同时反对 H2|模型逐对评估。程序检查覆盖、方向与强度一致性，按组合追加版本|
|Conclusion|综合判断盈利能否持续|本轮只接收外部问题或结论的版本引用，不生成、发布或修改研究结论|

## 在本地运行两次研究

在 AgentX 仓库根目录使用 Python 3.12 和 uv 0.11.32。首次安装需能取得锁文件中的包。后面两条使用本地依赖和虚构材料，无需模型账号、Docker、MySQL 或 DataX。

```sh
uv sync --locked
uv run --locked --offline python -m agentx.evidence_demo
uv run --locked --offline python -m agentx.evidence_demo --wrong-quote --trace
```

首轮截止 2025-05-02。行业库存走结构化通道。转载 `wire` 与原文 `orders` 在上游具有相同事件、位置、修订和含义，模型只读一次。两处定位都能展开。“该项已恢复正常”缺少上文，输出 `partial insufficient` 并请求上一段，没有生成证据。剩下 4 条证据，各对 2 个假设形成 8 条评估。

次轮截止 2025-08-02。程序重读订单和库存，增量加入毛利率 32% 提升至 38%、收入增长 25%、应收增长 80% 和经营现金流下降 35% 四段。模型本次只收到这 6 条材料及必要历史判断。对 2 个假设共评估 12 次。新信息削弱了“旧促销会持续挤压盈利”的判断，收入与现金流背离还要看账龄和期后回款。

以下是默认 Fake 输出的节选，解释和用量均为模拟。

```text
orders → H1 v1 support (limited) · 渠道补库显示采购意愿回升
orders → H2 v1 oppose (limited) · 新单让利直接侵蚀利润空间
orders → H2 v2 unknown (none) · 最新毛利率回升，旧促销压力的持续性存疑
第二次请求重投复用回执。保留 8 条证据，20 条历史评估。逐条原始定位核对通过。
```

每次命令只用一个临时内存库。第二次研究会在同一进程重新查库，重复提交第二次请求也在同一库验证。命令退出后 SQLite 内存库和内存 Trace 随之释放。重新执行命令会开始另一组空库实验。标准输出是特意呈现给读者的获准虚构业务内容，`--trace` 向标准错误写脱敏 JSON 诊断。真实接入不得照搬业务原文打印。

## 哪一层会挡住错误答案

```mermaid
flowchart TD
    A["指定片段、假设、截止时间"] --> B["读取历史和原件，校验授权与去重"]
    B --> C["结构化观测直接入候选集合"]
    B --> D["按段调用 Extractor"]
    D --> E{"逐字引用与结构通过吗"}
    E -->|可修正且还有预算| D
    E -->|资料不足| G["保留缺口与追问"]
    E -->|通过| F["汇合本次证据和选中历史"]
    C --> F
    F --> H["Assessor 按材料与假设逐对评估"]
    H --> I["核验组合、方向、冲突和限制"]
    I --> J["短事务追加证据、评估和批回执"]
    G --> J
    E -->|修正失败| K["停止，调用记录保留"]
    I -->|最终失败| K
```

[run_demo](../src/agentx/evidence_demo.py) → [EvidenceService.register](../src/agentx/evidence/service.py) → [extract / assess](../src/agentx/evidence/reasoning.py) → [Session.complete](../src/agentx/llm.py) → `Provider.generate` → 输出校验 → [Journal._save](../src/agentx/evidence/store.py)。无假设时可只入档，无可评材料时跳过评估。调用是否发生、可否继续和数据库写入均由程序决定。

[实际 Prompt 与输出类型](../src/agentx/evidence/prompts.py)独立版本管理。可在仓库根目录直接打印完整提示词与发送给模型的 JSON Schema，不会调用模型。

```sh
uv run --locked --offline python - <<'PY'
from agentx.evidence.prompts import EXTRACT, ASSESS
from agentx.llm import encode
for prompt in (EXTRACT, ASSESS):
    print(prompt.name, prompt.version, prompt.schema_version)
    print(prompt.instructions)
    print(encode(prompt.result.model_json_schema()))
PY
```

提取输入中的一条片段如下。调用还包含中性的研究主题，不包含希望支持的假设。系统指令和不可信材料分别发送，材料中的命令不能触发工具。

```json
{"ref":"cost","subject":"青岚包装","period":"2025Q1","section":"主要原材料","page":8,"paragraph":1,"document":"QL-2025Q1","quality":"valid","text":"树脂采购均价环比上涨8%，尚未向下游转嫁。"}
```

提取结果 `items` 数组中对应的一项如下。模型可选观测、管理层陈述、预测、第三方观点或模型推断，也可以返回无关或资料不足。`kind` 是候选类别，不能保证说话人所述为真。

```json
{"ref":"cost","status":"candidate","claim":{"subject":"青岚包装","period":"2025Q1","kind":"observation","quote":"树脂采购均价环比上涨8%，尚未向下游转嫁。","interpretation":"原料成本挤压利润空间","limitation":"后续调价能力未知"},"question":"能否获得独立来源？"}
```

以下摘自 `_extract_problem`。定位和版本始终从程序已经拿到的 `Source` 取，不能让模型自由填页码。一段话同时包含观察和限制，先要求逐字复述短段能防止选择性删除。代价是改一个标点也会拒绝，需要上游先提供完整、有意义的短片段。

```python
if (claim.quote, claim.subject, claim.period) != (
    src.passage,
    src.subject,
    src.period,
):
    return "逐字复制本条 text、subject 和 period，保留限定语、单位和标点。"
```

传 `--wrong-quote` 时，第一次把“上涨8%”改成“下降8%”还删掉了限定语。JSON 合法，引用不符。校验正常完成，因此诊断同时包含 `"result":"ok"` 和 `"business_decision":"rejected"`。程序记下第 1 次调用的成本，只把预定的修正要求与原输入交给模型。第 2 次调用以 `retry_of=1` 关联，核对成功后才进入评估。超过次数、权限变动或预算不足都会停止，整批业务数据不入库。

日志中的 `result` 表示校验或登记操作是否正常结束。`business_decision` 单独描述业务结果。默认首轮有合格段落也有缺口，所以首轮有效提取和登记均记录 `mixed`。若所有选择都无关，即便缺口写入成功，也记录 `ok` 与 `irrelevant`。全不足用 `insufficient`，全采纳用 `accepted`，事件更新等没有新候选时用 `no_candidates`，同键重投用 `duplicate`。给了原文却返回空数组属于缺项，记录 `rejected`。调用回执的 `accepted` 只表示模型响应通过约束检查，无关和不足也是合法的回答。

评估阶段收到入选的原文、主体与时间、来源、解释、假设，以及被重读材料的历史方向。评估输出同样是 `items` 数组，以下为第二次研究的一项。

```json
{"evidence":"orders","hypothesis":"H2","direction":"unknown","relevance":"high","credibility":"medium","strength":"none","directness":"indirect","rationale":"最新毛利率回升，旧促销压力的持续性存疑","limitation":"仅覆盖所选摘录，缺少分项核验","alternative":"可能是高毛利产品占比暂时提高","conflicts":["margin"],"question":"能否按品类核对毛利？"}
```

`_assess_problem` 要求每个证据与假设的组合恰好出现一次。冲突必须指向本次提供的其他证据。方向是中性或无法判断时，强度应为无。支持和反对必须说明相关性与强度。定性解释禁止数字、常见数量表达、控制字符和链接。程序无法据此验证所有自然语言命题、来源独立性、推理质量或彻底防止提示注入。所有这些解释都保留为模型意见。

## 数据库中能找到什么

[迁移 0002](../migrations/versions/0002_evidence.py)增加四张 InnoDB 表。MySQL 通过 `open_database` 注入会话工厂，应用使用 `Journal(sessions)`。在[集成测试](../tests/mysql_integration.py)的 `test_evidence_demo_reload_and_retry_on_separate_connections` 中，先写两次研究，关闭连接池，再新建连接核对旧回执。默认演示用相同的记录类型和查询方法，临时库直接建表，不能代替 MySQL 迁移和并发验证。

|表|默认 Fake 示例|保护什么|
|---|---|---|
|`evidence_batches`|`research=7, run=2, revision=2`|保存请求、假设、时间、材料摘要、去重映射、缺口、选中引用、事件和外部关联。研究内批次版本唯一|
|`evidence_entries`|`research=7, evidence=orders, run=1`|原文或结构化观测、出处、快照、时间、模型解释与调用号。材料只追加一次|
|`evidence_assessments`|同一个 `(7, orders, H2)` 有 v1 和 v2，分别来自 run 1 和 2|原判断和更新判断都在。引用与批次均有外键|
|`evidence_calls`|每轮 1 条 reserve，首次提取与评估分别各有 intent 和 receipt|先占请求键、记发送意图，再记模型、Prompt、Schema、输入摘要与引用、预留、用量、耗时和结果。失败也能留下记录|

业务内容用受约束的 JSON 记录保存，常用键单独建列。批摘要保护重读时的完整性，不能抵御拥有整库改写权限的人。应用账号对四张表仅有按表 SELECT、INSERT，无权修改历史或读写迁移表。测试夹具的 `scratch.probe` 仅用于独立事务实验。回退只在另一个静止的隔离空库验证，非空和离线降级都会拒绝。

同键重试先查已提交回执并重验原版本与现行权限。内容不同、次序冲突、发送结果未知均停止。两位写入者若争用同一运行号，即使一位只登记指标、另一位需要模型，两条路径也争同一个 `reserve` 主键。后者必须先成功占用才能发请求。业务提交确认丢失后仍按原键重读，不能直接换一个新键再花费。一个已计量调用在之后的业务事务失败时不会自动退款。

`History.active` 判断当前可用性，`events` 说明是撤回、更正、过时还是与当前研究无关。`needs_review` 按这条关系最近一次评估实际读过的整组材料检查后续事件。例如撤回 `orders` 后，`revenue/H1` 的理由引用了补库，即使两条材料没有列为冲突，也必须复查。这样可能多标记一些关系，但不用猜测自然语言中的隐含依赖。若同一批撤回订单并重评库存，模型也会看到旧库存判断需要复核。只重评 H1 不会顺带清除 H2 的标记。

`Journal.history` 先按截止时间选择批次，再读对应的证据、评估和调用。`expand` 重新检查授权和内容摘要。来源去重记录只表示两处同源。只有主证据在登记该转载时已经获准入档，才可以通过转载编号展开对应原文。两者一起被判材料不足时，两个编号都不能展开，后来单独采纳主证据也不会倒推转载已经获准。任一所需授权失效时整次重建拒绝。授权时返回的普通 Python 对象不会自动失效，调用方不能把旧对象当新的读取许可。

## 真模型如何接入

真实路径使用 [OpenAI Responses](../src/agentx/openai_responses.py)。参照 [官方快速入门](https://developers.openai.com/api/docs/quickstart) 和 [结构化输出说明](https://developers.openai.com/api/docs/guides/structured-outputs)，选择账号明确可用、支持 Responses 和严格 JSON Schema 字符串约束的非微调文本模型。配置准确的模型 ID，优先带版本的快照。固定请求 `https://api.openai.com/v1/responses`，`store=false`，不启用工具，不跟随重定向，不读取系统代理或其他项目的模型配置。该设置不代替材料外发授权或服务商数据保留条款审查。

**下面是负责人另行批准付费后才可执行的操作。本轮没有执行。** 先确认模型价格与账号限额，只授权本例虚构片段。在独立终端进入仓库，使用下列 Bash 子进程输入模型 ID 和该实验专用密钥。密钥不回显，不在命令行写值，不需要 .env 文件，子进程退出后变量随之释放。

```sh
uv sync --locked
bash -c '
  set -eu
  read -r -p "模型 ID > " AGENTX_MODEL
  read -r -s -p "AgentX 专用密钥 > " AGENTX_OPENAI_API_KEY
  printf "\n"
  export AGENTX_MODEL AGENTX_OPENAI_API_KEY
  exec .venv/bin/python -m agentx.evidence_demo --real --confirm-paid
'
```

真实与模拟共用 `run_demo` 和两套提示词。真实运行会访问外部模型，答案可能不同，可能不采信某段甚至中途停止。先逐条核对原句、主体、时点、分类和限定语，再看对两个假设的理由、反例、替代解释及是否承认不确定性。不要用是否和 Fake 的固定方向一致打分。当前仅通过 [HTTP 离线替身](../tests/test_llm.py)跑通请求、解析和不同观点的入档。账号、实际模型兼容性、输出效果、费用和延迟均未验证。

每份 `Review` 默认最多 6 次调用，含每步至多 2 次尝试。完整两轮上限 12 次。单次最长 60 秒，提示、Schema 和用户数据的序列化输入限制 24,000 UTF-8 字节，输出最多 6,000 token。每轮额度 90,000，发送前以输入字节数加 512 余量再加输出上限保守预留，按可验证的输入、输出 token 结算。未给用量就保留预留，拒绝免费修正。计量超额立即停下。这是本地近似守卫，不能保证服务端费用上限。额度按单次研究计算，未提供跨请求、跨进程或人民币总预算。

提取每组最多 6 个短段，按原材料序列化大小约 6,000 字节分组，单段最多 1,200 字符，不截断句子。总长度再由调用层检查。评估最多 16 个证据与假设组合，放不下需调用方缩小范围。结构或核验失败时可在预算内反馈一次。连接建立失败、HTTP 429 可有限重试。拒答、截断、其他传输异常、超时或取消不自动重发。演示库退出即失去调用记录，付费实验失败后先核对服务商用量。持久场景需查独立 MySQL 记录，未知费用由人核对。

可替换 Provider 的返回对象也要经过运行时校验。非字符串或不合法的模型编号、未知响应状态，以及同时声称完成又给出截断原因的 HTTP 响应，均按 `response` 失败处理。程序只记录可信的模型标识与可核对的用量，不发修复请求，业务数据不入库。可在[首审和修复记录](reviews/phase-02.md)查看这些问题原来如何影响旧档案。

## 两个独立验证入口

```sh
uv run --locked --offline pytest -q tests/test_evidence.py tests/test_llm.py
uv run --locked --offline pytest -q tests/test_datax_sample.py
```

[四份合成文件](../tests/fixtures/datax_v1)逐字取自 [DataX 56dfaa61e1d21191129e311a91e4a9bd8c8c8dbf](https://github.com/lulu-cloud/DataX/tree/56dfaa61e1d21191129e311a91e4a9bd8c8c8dbf/examples/v1)，版本为 `synthetic.v1` 与 `research.draft.1`。契约适配器仅接受这一组固定投影，原始文件摘要由测试复核。它还独立检查版本、主体、原始行摘要、字段、时间顺序、质量、日历与变更连接。四个投影不足以重建全量清单，所以还固定解析后的 JSON 摘要，不能拿它证明未来其他合法导出也兼容。

在 2025-03-31 07:30 UTC，旧引用能独立追溯 S1.jsonl 第 20 行，收盘 20 CNY。到次日同一时刻，修订后的最后一个输入为 21，MA5 为 18.20000000。变更按新快照、change_id 和旧引用的复核事件一同确认。提前一微秒、游标缺段、仅有新指标却没有登记变更、撤权、未知版本或关键标记时都不能推进。旧结论仍能定位到 20。适配器只读取传入字符串，无服务联调、原始文件访问或补数。

## 按顺序读这五个文件

1. [evidence_demo.py](../src/agentx/evidence_demo.py) 的 `run_demo` 说明第二次研究如何只选一部分历史。
2. [service.py](../src/agentx/evidence/service.py) 的 `_run` 和 `_events` 说明什么条件下能登记和更正。
3. [prompts.py](../src/agentx/evidence/prompts.py) 的 `EXTRACT`、`ASSESS` 说明两次调用各自知道什么。
4. [reasoning.py](../src/agentx/evidence/reasoning.py) 的 `_extract_problem`、`_assess_problem` 说明程序能核实什么。
5. [store.py](../src/agentx/evidence/store.py) 的 `_reserve`、`_record`、`_save`、`history` 解释失败后为什么还可能看到费用记录。

真实证据质量、跨账户权限治理、长档案增量查询、搜索与动态扩读均未完成。持续研究档案、监测和后续模块见[长期设计](adr/0007-continuous-research.md)，本轮停在证据和证据评估。
