# Phase 2 Evidence 独立评审记录

## 首审 · 要求修复

**范围**　[1e86e36a018892111c0e05660de0aea36c0d6b5a 至 e1df462364f1278c8d860c881e1ff28bbc67a99c 的差异](https://github.com/lulu-cloud/AgentX/compare/1e86e36a018892111c0e05660de0aea36c0d6b5a...e1df462364f1278c8d860c881e1ff28bbc67a99c)。独立 Reviewer 针对首审提交给出 **CHANGES_REQUESTED**，P0 为 0，P1 为 2，P2 为 4。以下编号只属于本轮。

独立 Reviewer 在没有安装 DataX 的非编辑环境核对了 20 个安装模块与源码、4 份固定合成文件、Ruff 静态和格式检查及 237 项测试。复现了第二轮基线对新校验操作输出 other 和 ok，本轮错误引用可以输出 ok 和 rejected。通过离线 HTTP 替身把所有方向改成 unknown，仍保留 8 条证据与 20 条评估。把所有文本都判为不足时只剩 1 条结构化证据与 4 次历史评估。拒答、超时、截断及额外工具输出均只请求一次，没有业务入档。

独立 Reviewer 本地只用内存库，另核对[首审提交 CI](https://github.com/lulu-cloud/AgentX/actions/runs/51814944892/job/160188348962) 的 237 项测试和 MySQL 8.4.13 的 16 项集成。总协调另在独立临时 MySQL 8.4.13 空库复跑 16 项并核对权限、并发、事务与清理。没有调用真实模型。

### P1-01 · 无效的响应模型身份会损坏历史读取

[原调用层](https://github.com/lulu-cloud/AgentX/blob/e1df462364f1278c8d860c881e1ff28bbc67a99c/src/agentx/llm.py#L237-L297)检查返回文本和计量，但直接用不校验更新值的 `model_copy` 写入回执。先登记库存，再让替换 Provider 返回 `Reply.model=101`，订单仍能登记。重新读库时回执无法按字符串还原，旧截止时间也读不出来。

### P1-02 · 只看显式冲突会漏掉支持性依赖

[原判定](https://github.com/lulu-cloud/AgentX/blob/e1df462364f1278c8d860c881e1ff28bbc67a99c/src/agentx/evidence/records.py#L142-L154)只检查证据自己和冲突列表。两次研究后撤回 `orders`，`revenue/H1` 和 `inventory/H1` 的理由依赖补库，但仍标为无需复查。

### P2-01 · 空指标输入泄漏解析异常

独立 Reviewer 在 1,563 个导出变体里发现两个未归类的 IndexError。`inputs=[]` 和 `inputs=""` 都会在[长度检查之前](https://github.com/lulu-cloud/AgentX/blob/e1df462364f1278c8d860c881e1ff28bbc67a99c/src/agentx/datax_sample.py#L171-L178)读取最后一项。

### P2-02 · 未采纳的转载能经别名展开

`orders` 和 `wire` 因同源而只提取一次。若原文被判资料不足，二者都没有入档。[原展开逻辑](https://github.com/lulu-cloud/AgentX/blob/e1df462364f1278c8d860c881e1ff28bbc67a99c/src/agentx/evidence/store.py#L181-L191)拒绝原文却允许用转载编号取回材料，把同源关系当成已采纳关系。

### P2-03 · 互相矛盾的响应状态会被接受

HTTP 替身同时返回 `status=completed` 和非空 `incomplete_details`，其中说明已达到输出上限。[原解析器](https://github.com/lulu-cloud/AgentX/blob/e1df462364f1278c8d860c881e1ff28bbc67a99c/src/agentx/openai_responses.py#L107-L122)仍接受文本。

### P2-04 · 全部无关时日志错误地显示已采纳

只看 `orders`，模型返回 `irrelevant` 和空 claim。库中没有新增证据，只有无关缺口。[原校验](https://github.com/lulu-cloud/AgentX/blob/e1df462364f1278c8d860c881e1ff28bbc67a99c/src/agentx/evidence/reasoning.py#L120-L132)和登记却都输出 ok 与 accepted。

## 首轮修复 · 开发自测

开发者先在原实现复现上述六项。以下结果描述实现与自测，不能替代独立复审。

|编号|处理方式与回归|
|---|---|
|P1-01|[调用层](../../src/agentx/llm.py)分别核验身份、状态与计量，校验后构造并重验回执。非字符串、空白、超长身份及异常状态均按受控响应失败处理。合法的 37 个输入和 12 个输出 token 仍计量。旧截止只加载可见批次的业务与调用数据。新增[真实 MySQL 跨连接回归](../../tests/mysql_integration.py)验证失败重开、原证据可读、旧键不重发|
|P1-02|[重评判定](../../src/agentx/evidence/records.py)回到该关系最新版实际评估的材料集合。材料有后续事件则保守提示复查，独立评估不受牵连。同批撤回与重评时，旧方向也标注受影响。新评估只更新该组合，其他假设仍待查|
|P2-01|[样例适配器](../../src/agentx/datax_sample.py)先验列表类型、长度和每项结构，再按位置读取。另对所有嵌套字段逐项替换，新增的 1,212 个类型或值变体都经 [Rejected 回归](../../tests/test_datax_sample.py)拒绝。这组与独立 Reviewer 的输入集合不同|
|P2-02|[可展开别名](../../src/agentx/evidence/records.py)按批次顺序建立。当批或此前登记主证据才可展开，未来单独采纳原文不能追认早先的转载。缺上下文和无关两种情形都覆盖|
|P2-03|[Responses 解析](../../src/agentx/openai_responses.py)拒绝完成状态与任何非空截断详情同时存在，保留可信模型及用量，不触发修复。见[离线 HTTP 回归](../../tests/test_llm.py)|
|P2-04|[业务分类](../../src/agentx/evidence/records.py)同时用于校验与入档，区分无关、不足、混合、全采纳和无新候选。响应漏掉指定材料时仍拒绝。用[业务回归](../../tests/test_evidence.py)核对 JSON 和 SDK Span|

离线锁定非编辑安装通过 274 项测试和 Ruff 两项检查。安装内容与源模块逐字相同，未安装 DataX。两条演示在网络和外部进程受阻的审计环境通过。隔离 MySQL 8.4.13 空库 17 项通过，临时实例与数据已清理。未触碰真实模型、V2 或生产库。

## 第一次独立复审 · 通过

**评审提交**　[56527de7d365ca494895a45f63ff35bb9a7993ea](https://github.com/lulu-cloud/AgentX/commit/56527de7d365ca494895a45f63ff35bb9a7993ea)。独立 Reviewer 检查了相对[首审版的 18 个文件](https://github.com/lulu-cloud/AgentX/compare/e1df462364f1278c8d860c881e1ff28bbc67a99c...56527de7d365ca494895a45f63ff35bb9a7993ea)和相对[第二轮验收版的累计 45 个文件](https://github.com/lulu-cloud/AgentX/compare/1e86e36a018892111c0e05660de0aea36c0d6b5a...56527de7d365ca494895a45f63ff35bb9a7993ea)。

**结论**　PASS。首审 2 项 P1、4 项 P2 全部关闭，新增 P0、P1、P2 均为 0。

|编号|独立 Reviewer 的复验结果|
|---|---|
|P1-01、P2-03|24 组无效 Provider 回执和 19 组矛盾的 HTTP 响应均受控拒绝，保留可信的 37 个输入和 12 个输出 token。旧历史仍可读，同键不重发|
|P1-02|7 类材料事件在同批和后续批次共 14 组。撤回补库材料会触发关联评估复核。仅重评 H1 后，H2 仍待查。按整组输入检查可能多提示复核|
|P2-01|原有 1,563 个和新增 1,056 个导出变体均返回 Rejected，没有再泄漏下标异常|
|P2-02|4 组转载展开与撤权检查通过，未采纳的转载不能借同源关系展开|
|P2-04|27 组业务判定分别核对 JSON 与 SDK Span，登记成功可以与材料无关或不足同时成立|

独立 Reviewer 另核对 20 个安装模块、183 个链接，通过 Ruff 静态和格式检查、274 项离线测试与 3 条演示命令。本地使用内存库，并核对[同一提交的 GitHub Actions 作业](https://github.com/lulu-cloud/AgentX/actions/runs/51816372975/job/160192919270)，确认 274 项离线测试和 MySQL 8.4.13 的 17 项集成通过。开发方与总协调另各自运行临时隔离 MySQL。未调用真实模型，语义效果与实际费用仍未验证。

本次 PASS 只覆盖上述实现提交。归档提交仍须独立复核，第三轮等待负责人验收。未进入 Phase 3。
