# 从一次管理层陈述追到原文、行情和两版判断

假设研究员想核对“公司收入增长能否持续”和“需求与价格表现是否同向”。把一段经营讨论、一项收入观测和披露前收盘价交给程序。第一轮模型只读经营讨论，返回整段原句、材料类型和待核实问题。第二轮模型才看到通过校验的段落、两项结构化观测和两个假设。三条材料都入选时有六个关系。价格只能用于考察同期表现，程序不会把股价变化写成经营变化的证明。

下文保留第四轮教学示例和 v1 档案解释。第五轮新增[有界阅读与表格核验](READING.md)。当前命令接受 v1、v2 的 `preview` 和 `show`，仅接受带 `reading` 的计划进行新 `run`。旧计划回查使用原始库 `agentx_round04`，新计划读写隔离实验库 `agentx_round05`。回查时把导出定向到新的私有目录，保留第四轮原档。

## 先用合成样本复现

在 AgentX 根目录，用 Python 3.12 和 uv 0.11.32。首次同步需要取得锁定依赖。之后的示例不需要 DataX、Codex、账户、外部数据库或网络。

```sh
uv sync --locked
uv run --locked --offline python tests/study_walkthrough.py
```

[离线脚本](../tests/study_walkthrough.py)只调用测试目录内生成的临时子进程。可看到“登记证据 3 逐项评估 6”“回读批次 1 新增调用 0”，定位 `11.pdf#page=2&paragraph=1` 和完整合成段落。同一段落对 H1、H2 的相反方向是测试脚本提供的结果，仅验证存取能力，在真实实验中不得用作答案。关闭后清除临时文件和数据库。

还可分别运行只读预览和两期回归。

```sh
uv run --locked --offline python - <<'PY'
import subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "tests")
from test_study import report, write_plan
with tempfile.TemporaryDirectory() as directory:
    plan = write_plan(Path(directory), report())
    subprocess.run([sys.executable, "-m", "agentx.study", "preview",
                    "--plan", str(plan)], check=True)
PY
uv run --locked --offline pytest -q tests/test_study.py::test_selected_sources_subprocess_durable_readback_and_reassessment
```

第一条示例输出 `research=19`、`run=1`、`max_pairs=6`、三条选择和重建日期。只读预览不会查询历史库，也不能保证旧证据仍可召回。第二条有两项测试。模拟子进程正常回答的版本和先故意改写原句再修正的版本都要通过。检查 [test_study.py](../tests/test_study.py) 可看到第二期只召回旧收入记录，追加两项 v2 判断，不发送旧行情。脚本退出自动清理示例目录，测试用内存库随连接释放，pytest 临时文件由其标准保留策略管理。

## 从冻结材料到研究计划

1. 操作人使用提供方的目录、关键词、结构化查询和上下文展开先选材料。先记录假设版本、提出时间和来源，避免看到结果后编写预期答案。复评保留同一基准。获准读取和获准发送是两项不同权限。
2. DataX 交付每份报告一个 `research.report.v1` 文件和独立 SHA-256。`market` 可为空或 `market.v1`。AgentX 不读取 DataX 内部库，也不调用行情接口。计划使用普通 JSON、绝对路径和可信摘要。下面是合成示意，摘要和路径要换成实际交付清单。请勿把实验计划、真实数据或输出提交仓库。

```json
{
  "symbol": "609900.SH",
  "company": "合成公司",
  "packages": [{
    "path": "/private/example/11.json",
    "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
  }],
  "research": 19,
  "run": 1,
  "as_of": "2026-07-15T09:00:00+08:00",
  "cutoff": "2026-03-25",
  "topic": "需求变化是否伴随收入和价格变化？",
  "hypotheses": [
    {"id": "H1", "statement": "营业收入增长具有持续性。"},
    {"id": "H2", "statement": "价格与需求表现同向。"}
  ],
  "proposed_at": "2026-07-15T08:00:00+08:00",
  "hypotheses_source": "研究员预先登记",
  "incoming": [
    {"ref": "d11.aaaaaaaaaaaaaaaa.p2.1", "reason": "检查管理层的限定语"},
    {"ref": "d11.aaaaaaaaaaaaaaaa.f.revenue", "reason": "核对合并营业收入"},
    {"ref": "11.PRE_CLOSE", "reason": "查看披露前基准价"}
  ],
  "recall": [],
  "reading": {"passages": [], "history": [], "radius": 1, "byte_limit": 9000}
}
```

- `cutoff` 是东八区研究截止日，控制哪些报告和行情可见。包内报告期末须早于披露日，披露日不得晚于包内截止日，包内截止日不得晚于研究截止日。`as_of` 是实际本机可见性检查时点，不能早于包发布时间或假设提出时间，不能设在未来。未知披露钟点和未知原始抓取时间留空。向模型发送研究截止日和披露日，屏蔽研究问题之后的本地导出时间。这些结果一律属于事后重建。
- 研究号和运行号均为正整数。只用两条初始假设，`incoming` 与 `recall` 合计至多八个唯一引用。新增材料须含一至两段正文，单段至多 1200 字符，加上定位和元数据后整个提取组不超过 6000 个 UTF-8 字节。禁止截断拼接。每份包最多 32 MB，每个研究计划一至四份包。复评要列出历史批次依赖的原始包，并显式选择少量已入档旧证据。通过 `recall` 复用同日行情。
- `PackageReader` 每次读取复核原计划和目标文件摘要，按只读范围、研究身份、稳定引用、时间和质量返回 `Source`。包内可变字典只用于解析。索引保留不可变的行文本和冻结的元数据，公开视图只给出脱离索引的只读报告头。财报引用用文档号、PDF 摘要前缀及段落或指标名，数据库保存完整摘要。段落用页码与段落号定位。表格定位还包括行列，衍生事实保留来源单元格数组。可由 `document` 与 `snapshot` 找回原 PDF，再按 `locator` 对照页面。程序核对的是冻结包的同一片段，人工和提供方仍须回 PDF 检查解析准确性。
- 市场引用为 `文档号.指标名`。指标的定义保存在 `section`，交易起止日保存在 `period`。`document` 是行情文件摘要，`snapshot` 是提供方快照。`fact.lineage` 逐项保存交易日、来源、原始行号或 JSON 指针及行摘要。仅接收明确前复权的本地 CSV 或明确未复权的指定图表文件，拒绝模拟标志、空值或非 `ok` 的所选指标。日期必须递增，披露日不进入任一侧。前复权因子历史未知，未复权价格可能受除权影响。对同一证券、披露日、快照和指标的重复材料按同源处理。具体窗口、缺失值、收益率和波动率公式由 DataX 维护。消费方按指标名核对单位、血缘条数、来源、正数定位及日期。单行价格要等于输入观测，收盘字段不得被替换。两种来源均无本轮可核实的成交量和成交额，因此拒收相关指标。审计用的事后标记和模拟标记只接受 JSON 布尔值。

### 为什么摘要正确还要检查行情

假设六个已定位收盘价从 100 变到 105，包内却写着五日收益率 −0.05。文件摘要只能证明正在读取交付的那份包。若直接发给模型，就会让它拿方向相反的事实作判断。[消费约束](../src/agentx/study/materials.py)中的 `_check_window_value` 对照已交付的收盘价核验收益率、均线、总体波动率和最大回撤。采用对应版本约定的 40 位十进制精度和八位小数五成双，避免受进程内其他计算的舍入设置影响。遇到差异直接拒收，不在本机补算、发布或覆盖 DataX 的值。

`_check_locations` 分别处理两种原始位置。压缩成单行的 JSON 可以有很多天，一个指针只能指向一天。CSV 可以按任意日期顺序存放，先按物理行号排序，再检查包含首尾的行区间是否交叠。跨指标允许同一交易日复用同一行，同时要求来源、收盘价、共同窗口和开高低范围一致。这样仍不能证明原始行情文件正确，交易日完整性和来源核对由提供方负责。

## 获专项授权的实际运行

保留同一个私有根目录，父目录要已存在。命令行参数由操作人给定，研究包不能提供二进制、数据库地址或额外参数。`preview` 纯本地。`show` 用新事务读库并按原计划验证来源，生成新的导出目录，不发起模型请求。`run` 会实际发送选段并使用已有 Codex 订阅。下面演示一次已获授权的调用，停止在该批次，核对后再决定后续范围。

```sh
uv run --locked --offline python -m agentx.study preview --plan "$PLAN"
uv run --locked --offline python -m agentx.study run --plan "$PLAN" --root "$ARCHIVE" \
  --confirm-local-mysql --confirm-codex --codex "$CODEX_BINARY" --model "$MODEL" --max-calls 2
uv run --locked --offline python -m agentx.study show --plan "$PLAN" --root "$ARCHIVE" \
  --confirm-local-mysql
```

`--offline` 仅控制 uv 的依赖获取。模型调用仍会连接服务。`PLAN`、`ARCHIVE`、`CODEX_BINARY` 均为绝对路径。`MODEL` 为当前订阅明确支持的模型名。操作人须先确认已获授权的现有 ChatGPT 登录和受信 CLI。代码不检查或读取认证文件，不建立登录，不变更用户设置，不接收 API 密钥，不自动换模型。真实运行与查看需要预先隔离的 MySQL，按迁移 0002 单独配置应用账号和表级 SELECT、INSERT。安全注入 `AGENTX_DB_HOST=127.0.0.1`、`AGENTX_DB_PORT`、`AGENTX_DB_NAME=agentx_round05`（仅回查旧计划时选原始库）、`AGENTX_APP_USER` 和 `AGENTX_APP_PASSWORD`。不要将密码写在示例、参数、命令历史或日志里。端口回环检查不能证明没有远程转发，启动前由操作人核查真实端点和权限。

## 检查一次调用

下列前两步说明第四轮 v1 的处理，v2 的辅助阅读和配对字段见[新版流程](READING.md)。调用计量与确认路径共用。

```mermaid
flowchart TD
    Plan[计划和材料指纹] --> Gate[按时间和权限读取]
    Gate --> Extract[只从选中段落提取候选]
    Extract --> Validate[整段原文与主体期间核验]
    Validate --> Assess[各证据逐假设评估]
    Gate --> Facts[确定性结构化观测]
    Facts --> Assess
    Assess --> Check[组合及引用检查]
    Check --> Store[登记证据与关系版本]
    Store --> Read[新事务复核及本地报告]
```

1. [experiment._record](../src/agentx/study/experiment.py) 经 [EvidenceService.register](../src/agentx/evidence/service.py) 检查运行键和历史。`extract.v1` 不发送既有观点。候选须准确复制输入的主体、期间和整段原话，程序据此核对标点、单位和原始数字。无关或缺少上下文的片段以 `gaps` 留存。结构化事实直接登记，不由模型誊写数值。
2. [assess.v1](../src/agentx/evidence/prompts.py) 按证据和假设的笛卡尔积检查完整性。解释、局限和替代原因只能给出定性文字，冲突必须指向本批其他材料。复评时只传被选择的旧材料和先前判断摘要。程序不验证商业含义和因果推理。原始回答与最终判断都要人工复核。
3. [Session.complete](../src/agentx/llm.py) 先校验范围，再写调用意图，再次检查权限后调用 [CodexCLI.generate](../src/agentx/codex_cli.py)。第五轮固定使用 `--max-calls 2`，提取和评估各至多一次，不自动重试。程序另支持显式选择 3，最多多一次格式或内容纠错。每次纠错额外消耗一个调用名额，与失败尝试一起计入 12 次总上限。超时、进程异常、工具事件和缺少用量的错误答案不自动重发。每次上限 180 秒。输入预算 32000 字节，额外预留 32000 tokens 容纳 CLI 上下文，每次输出预算 14000 tokens，单批 240000 tokens。CLI 无本实验可用的服务端输出限额参数，收到用量后才检查超支。这些预留不代表计费。CLI 内部重连或服务内部处理次数无法据此识别。
4. `evidence_calls` 先留意图再记结果，失败也不删除。`evidence_batches`、`evidence_entries`、`evidence_assessments` 在短事务中一同提交。模型运行期间不持有事务。同一研究号和运行号的相同请求重读已有记录，不重复调用。看到孤立意图或提交状态不明时，先用原计划 `show` 并核对数据库、调用目录和失败回执。不能把未拿到结果当成未发出请求。
5. 本轮 `$ARCHIVE/calls/001` 至 `012` 由原子建目录占位。失败、取消和崩溃均不归还。所有操作人必须使用同一根目录，不得换目录或删除占位重置计数。`request.json` 包含原始标准输入、任务指令、JSON Schema 和选定数据。`response.json` 保留成功解包的最终回答原文，包括业务校验拒绝的文本。`status.json` 记录受控状态和可用的用量。保留受控事件类型序列与终态，工具细节、推理中间过程、任意 stderr 和异常详情不入档。
6. `$ARCHIVE/runs/研究号/运行号/001` 及后续编号分别保留每次执行的计划、运行状态、受控 `log.jsonl`、含父子 ID 与诊断计数的 `trace.json`，运行模式另有 `limits.json`。核对成功才导出 `result.json` 和 `report.md`。`result.json` 里的 `batch.attempts` 按调用序号对应原运行的 `call_slots`，`assessed_evidence` 可逐条展开来源，`previous` 保存复评旧判断。`show` 和幂等重读的新档案不新增调用。对照原运行目录看输入输出。
7. 通过 `report.md` 核对每个假设下的支持、反对、中性和未知判断。`requested_model` 与 `response_model` 分开。没有服务实际型号或可靠用量时，JSON 为 `null`，报告标 `unavailable`。缓存输入属于输入量的一部分，推理输出属于输出量的一部分，避免重复相加。现有订阅没有逐笔货币成本可供程序核算。

## 为什么不能只靠只读工作目录

本机核对版本为 `codex-cli 0.180.0-alpha.5.1`，依据 `codex --help`、`codex exec --help`、[非交互模式](https://developers.openai.com/codex/noninteractive/) 和[配置架构](https://developers.openai.com/codex/config-schema.json)。该命令只在一次性空目录工作，外层只传 `HOME`、固定系统 `PATH`、`LANG` 和临时目录，不继承应用密钥、数据库或代理配置。使用 `--no-daemon -a never exec`、只读沙箱、忽略个人配置、禁止记忆和子代理、关闭搜索及可执行工具，禁用项目指令和自定义 MCP 服务，使用 `--ephemeral --json --output-schema`。只接受单个完成回合，出现命令、文件修改、工具等事件即失败。启动阶段有些配置提醒也使用错误事件外形。全部拒收已发出的警告和错误事件。即使退出码为零、最后一项写着完成，只要同一事件又报告失败状态、错误或截断信息，仍拒收并记录可核实的用量。限制 stdout 为 1 MiB，stderr 为 128 KiB，超限、取消或超时清理独立进程组。

应区分请求和实际生效的能力。[官方配置参考](https://developers.openai.com/codex/config-reference/)将 `shell_tool` 定义为命令执行开关，`unified_exec` 仅控制执行方式，忽略用户级关闭请求。隔离的空配置核查显示 `shell_tool=false`，`unified_exec=true`。同样，`code_mode=false`，保留宿主实现选择 `code_mode_host` 默认值。单独关闭该实现开关引起了启动错误形态的提示，因此移除该覆盖，保留代码模式关闭、禁止登录 Shell、限制工具和拒收异常事件。主动启用的实验开关仅用于跳过宿主技能发现，使用 CLI 的实验功能告警抑制项。调用档案列出实际请求禁用的开关，不能由请求推断当前账户和系统强制策略的最终状态。

这些限制依赖核准的本机版本、默认登录环境和系统策略。CLI 自身仍属于受信软件，需要读取其登录状态。不能将工具事件的事后拒收当成系统级文件隔离。CLI 能力或配置变化时需重查，存在无法禁用的额外权限时停止实验。实验根目录要求本人所有且权限 0700，归档文件以 0600 排他创建。授权材料、完整回答、数据库和私人配置只留获准本地环境。
