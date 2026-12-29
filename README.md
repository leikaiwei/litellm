# LiteLLM (Fork)

本仓库基于 [BerriAI/litellm](https://github.com/BerriAI/litellm)。本次核对以已合入的 [v1.115.1](https://github.com/BerriAI/litellm/releases/tag/v1.115.1)（`e52bd401869`）为准。下文时间均为北京时间。

**已发布**　[v1.115.1-fork](https://github.com/leikaiwei/litellm/tree/v1.115.1-fork) 对应 `a2986824dc9`。2026-12-30 03:46 主代理和 usage-api 恢复服务，使用同一镜像 `leikaiwei/litellm@sha256:44af72908790e50b0fffd36a26be2d81bba80f623418ff17373e53a97ac387f6`。[构建记录](https://github.com/leikaiwei/litellm/actions/runs/52583543479) · [发布流程](litellm/deploy/docker/README.md#fork-发布流程)

**1.115.1 合并说明**　计费入口迁至 `cost/entry.py`，保留本地计价开关和目录补缺。DeepSeek Messages 向上游重试判断传入原始消息，同时保留跨模型历史修复。缓存预测沿用上游的模拟转换上下文。升级旧账本实例时显式设置 `general_settings.use_spend_logs_ledger: true`，新版默认关闭。

**价格目录**　发布版已包含 `6c6b5ff811e` 补齐的 `anthropic/deepseek-v4-pro` 缓存读取单价。候选镜像的内置目录与发布标签逐字节一致。

**外部组件**　[准入插件](local_guardrails/README.md#request_admission-请求上下文准入)和[30 天正文清理](scripts/spend_log_body_retention.md)已纳入发布源码。实际插件、用量服务脚本和宿主机任务仍独立部署，本轮保留原文件及清理进度。

[现存补丁](#现存补丁) · [外部组件](#外部组件) · [已移除的补丁](#已移除的补丁) · [同步与发布记录](#同步与发布记录) · [下次同步](#下次同步)

## 现存补丁

路径相对于 [`litellm/`](litellm/)，仓库根目录的文件另行标注。回归测试保留时，只把仍有实现差异的部分列在这里。

### 计费与用量

**只按本地单价计费**　[`__init__.py`](litellm/__init__.py)、[`cost/entry.py`](litellm/cost/entry.py)、[`litellm_logging.py`](litellm/litellm_core_utils/litellm_logging.py)

上游网关回传的成本可能覆盖本地部署单价，导致流式与非流式费用不同。`litellm_settings.always_use_local_pricing` 或 `LITELLM_ALWAYS_USE_LOCAL_PRICING=true` 可启用本地计价，默认关闭。启用后，通用计价和日志路径跳过 `x-litellm-response-cost`、已写入的 `response_cost`、供应商报告费用和 `usage.cost` 快捷分支。上游报零也不能证明本地已配置免费价格。独立计价路径需分别核对，例如视频的 `provider_reported_cost_usd` 不受此开关统一控制。

**DeepSeek 兼容端点价格**　[主目录](model_prices_and_context_window.json)和[包内备份](litellm/model_prices_and_context_window_backup.json)

两份目录各增加 `anthropic/deepseek-v4-pro`，使 Anthropic 兼容端点能按该模型定价。输入、输出、缓存读取基础单价跟随同一文件的 `deepseek/deepseek-v4-pro`，不复制直连的错峰规则。1.113.1 发布版只写了旧字段 `input_cost_per_token_cache_hit`，计费器会把命中缓存的部分按普通输入计费。1.115.1 版补入 `cache_read_input_token_cost`，保留旧字段。[回归测试](tests/unit/test_deepseek_model_metadata.py)同时核对两份目录及混合命中时的实际费用。

用分别编译的扩展和回环模拟上游验证 Chat、Messages、Responses 的普通与流式请求。三轮重传历史共 36 次，修复前 24 次缓存命中轮费用不符，修复后全部与原生基础单价一致。未核对真实渠道账单。

**远端价格目录补缺**　[`model-catalog-refresh`](litellm/rust/crates/model-catalog-refresh/src/refresh.rs)、[`cost_map.rs`](litellm/rust/crates/model-catalog/src/cost_map.rs)、[`catalog.rs`](litellm/rust/crates/model-catalog/src/catalog.rs)

Python 代理和 Rust 网关的远端加载、刷新都经 `CostMap::read_fetched`。先校验下载内容，再补回内置目录独有的条目。同名模型整行采用远端值，合并后解析跨目录别名。版本和 ETag 仍取自原始响应。价格表由 [`bundled.rs`](litellm/rust/crates/model-catalog/src/bundled.rs) 在编译期嵌入，改 JSON 后须重建 Rust 扩展并验证实际加载的目录。

**流式 tokens 统计修复**　[`streaming_handler.py`](litellm/litellm_core_utils/streaming_handler.py)

`calculate_total_usage` 兼容字典、LiteLLM `Usage` 和 OpenAI SDK `CompletionUsage`。原来的成员判断读不到 SDK 对象的计数，直接汇总 SDK 用量对象时可把 87 输入、18 输出记成零。标准流式入口会先归一化用量，本次回环对照未复现同样的丢失。上游在 chunk builder 已做归一化，这里的汇总入口仍需独立处理。[回归测试](tests/unit/litellm_core_utils/test_streaming_handler.py)

**PostgreSQL 空字节修复**　[`proxy/utils.py`](litellm/proxy/utils.py)

`PrismaClient.jsonify_object` 在写入前剔除顶层字符串中的实际空字节，降低 SpendLogs 等写入触发 `22P05` 的风险。嵌套 JSON 的转义文本和其他序列化入口不在这条替换的覆盖范围内。

### 供应商兼容

**DeepSeek V4 路由、工具和推理历史**　[裸名路由](litellm/litellm_core_utils/get_llm_provider_logic.py)、[Chat](litellm/llms/deepseek/chat/transformation.py)、[Messages](litellm/llms/deepseek/messages/transformation.py)

- 裸名命中 `litellm.deepseek_models` 时选择 DeepSeek。Chat 同步和异步路径归一化工具 schema 的 `type: "custom"`。开启思考时保留已有 `reasoning_content`，缺失时先取 `thinking_blocks` 的可读内容，再走原生兜底。
- Messages 对具名自定义工具只保留 `name`、`description`、`input_schema` 和 `cache_control`，递归规范 schema，去掉自动追加 Anthropic beta 头的调用。
- 特定 thinking 相关 400 会触发修复重试。`redacted_thinking` 换成占位 thinking 块，含 `tool_use` 且缺少 thinking 的 assistant 历史补占位块。直连和 fallback 都可能触发，普通文本轮不补块。保留上游签名错误恢复。

**OpenRouter 工具参数**　[`openrouter/chat/transformation.py`](litellm/llms/openrouter/chat/transformation.py)

Chat 转换器移除 `function.parameters` 顶层的 `custom` 元数据，递归将 schema 中的 `type: "custom"` 规范为 `object`，避免 Claude Code 的 Agent 工具经 OpenRouter 转发时被目标模型拒绝。

### Anthropic Messages

**适配层参数和历史消息**　[`adapters/handler.py`](litellm/llms/anthropic/messages/adapters/handler.py)、[`adapters/transformation.py`](litellm/llms/anthropic/messages/adapters/transformation.py)

- 翻译请求和回填 `extra_kwargs` 时防止 `speed`、`cache_control`、`inference_geo` 漏入 OpenAI SDK。`mcp_servers` 在 `custom_openai` 和上游要求过滤的路由上去掉，支持的路由仍可透传。`top_k` 不作全局删除。
- 仅有 thinking、没有文本和工具调用的 assistant 历史补空字符串，避免发送缺少 `content` 的消息。合并工具附加参数时生成新字典，深层 schema 即使无法深拷贝也不会被这一步修改。
- 流式迭代器由上游处理。转换器读取 `finish_reason` 前仍判断 `response.choices`，防止空列表越界。Responses 桥接层另见已移除清单。

**能力头和部署级 guardrail**　[`litellm_pre_call_utils.py`](litellm/proxy/litellm_pre_call_utils.py)、[`custom_guardrail.py`](litellm/integrations/custom_guardrail.py)

`/v1/messages` 定向合入客户端的 `anthropic-beta` 和 `anthropic-version`，不靠通用请求头转发。部署级 pre-call 支持 `anthropic_messages`，使 fallback 落到目标部署后仍能执行该部署的识图等改写。执行标记沿用上游的 `finally`，未把这个钩子扩到 Responses。识图模型组不能再挂同一识图插件。

**生成、远程计数与缓存预测**　[`native/utils.py`](litellm/llms/anthropic/messages/native/utils.py)、[`native/handler.py`](litellm/llms/anthropic/messages/native/handler.py)、[`count_tokens`](litellm/llms/anthropic/count_tokens/transformation.py)、[缓存预测](litellm/llms/anthropic/prompt_cache_prediction.py)、[Rust Messages 路由](litellm/rust_bridge/host/routes/messages.py)

`prepare_native_request_body` 供外置准入和缓存预测准备原生请求，复用消息转换、参数删除、功能头及部署推理强度。Python 和 Rust 路由共用 `with_deployment_output_effort`。远程计数保留上下文管理、压缩、MCP 等选项，将旧 `output_format` 并入 `output_config.format`，保留其他输出设置。预测路径单独处理 `cache_control`。这些差异与已撤掉的本地 tokenizer 回移分开维护。

**Claude Code 两种审核模式**　[外置 callback](local_guardrails/README.md#claude_code_review-claude-code-两种审核模式)、[`safeguards.py`](litellm/llms/anthropic/messages/safeguards.py)、[代理配置](litellm/proxy/_types.py)、[管理端类型](litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts)

`general_settings.safeguards_classifier_model` 指定审核模型组。`claude_code_review_model_scope=client_only` 只分流客户端独立审核，默认的 `all` 还接管 Messages 服务端审核。`claude_code_review_always_allow` 默认关闭，开启时本地结果优先。接管服务端审核时，原生与桥接路径只替换对应的 `dangerous_tool_use` 结果，保留其他审核项。升级须一起验证普通响应、SSE、缓存和热更新，模型调用失败时不对审核模型做 fallback。

## 外部组件

**[请求上下文准入](local_guardrails/README.md#request_admission-请求上下文准入)**　在候选过滤和异步发送前检查 Chat、Messages、Responses，使用部署输入上限。Claude 普通请求以 `500000` 为远程复核触发线，可复用可信用量。加密 thinking、不可核验的历史和明确的上游超限另有处理。远程计数单次限时 120 秒，超时或指定临时错误最多重试一次。部署的 `model_info.skip_remote_count_tokens=true` 可跳过远程计数，本地输入上限仍生效。触发线与拒绝上限不同，单个部署被拒仍可走既有 fallback。[上游 #49764](https://github.com/BerriAI/litellm/pull/49764) 已按部署选择 tokenizer，仍不等于这套严格准入策略。

**[其他插件](local_guardrails/README.md)**　`parameter_compatibility` 按模型组拦截 `thinking.display=updates`。`local_content_policy`、`vision_to_text`、`kiro_session_affinity`、`thinking_switch`、`error_sanitizer` 分别负责内容规则、识图、会话亲和、思考开关与错误脱敏。注册和适用范围见[示例配置](local_guardrails/example_config.yaml)及各节说明。

**[个人用量服务](local_usage_api/README.md)**　`/usage` 按虚拟 key 查询 Prometheus 的今日及近七个中国自然日统计。服务与代理复用镜像，脚本单独挂载。单笔费用以明细与账本核对。

**[日志正文维护](scripts/spend_log_body_retention.md)**　宿主机定时任务按请求时间清理满 30 天的正文，保留基础账单。每天 23:00 开始，使用切表下界和独立游标，支持断点续跑。`main` 已合入 `a2a61ac66fc` 并对齐现场脚本与两个 unit。升级时保留原窗口和游标。手动调用脚本须显式传入 30 天和切表下界。

**[镜像发布](litellm/deploy/docker/README.md#fork-发布流程)**　[工作流](.github/workflows/docker_release_auto.yml) 按标签构建一次 `linux/amd64`，推送 GHCR，配置凭据时同时推送 Docker Hub。`proxy-runtime` 保留 Pillow，最终镜像执行 PNG 编解码检查。构建上下文排除本地运维目录、环境和 Rust 构建产物。

## 已移除的补丁

删除线只标已撤下的实现。上游覆盖、主动撤回、迁移到其他位置分开记录，保留的回归用例不算生产补丁。

### 已由上游覆盖

- ~~**预算窗口 reset_at 按 UTC 比较**~~　1.113.1 采用 [#53012](https://github.com/BerriAI/litellm/pull/53012)（`f508f3769e1`）。`reset_budget_job.py` 与对应测试均已和上游一致，含偏移时区和不同窗口长度。
- ~~**空回复不写响应缓存**~~　1.110.2 采用 [#50057](https://github.com/BerriAI/litellm/pull/50057)（`72228db5c60`）。通用缓存和原生 Messages 流式缓存均交还上游，已有空回复也不会重放。保留[空流与纯工具流回归](tests/unit/llms/anthropic/messages/native/test_response_cache.py)。
- ~~**Anthropic 服务端工具与搜索错误结果计数**~~　1.110.2 采用 [#51334](https://github.com/BerriAI/litellm/pull/51334) 的稳定分支回移 `f9134d36061`，1.113.1 含 `be623b5bdef`。`token_counter.py` 差异归零，保留[计数回归](tests/unit/litellm_core_utils/test_token_counter.py)。密文不可核验时的准入策略仍在插件。
- ~~**工具数组缺少 items 的计数回移**~~　最初按 [#46180](https://github.com/BerriAI/litellm/pull/46180) 回移。1.109.0 已有 [#47861](https://github.com/BerriAI/litellm/pull/47861) 的等价处理，删除本地实现。
- ~~**压缩摘要、搜索历史、tool_choice、内嵌 auto 图片计数回移**~~　1.109.0 已覆盖 [#44784](https://github.com/BerriAI/litellm/pull/44784)、[#48699](https://github.com/BerriAI/litellm/pull/48699)、[#48624](https://github.com/BerriAI/litellm/pull/48624)、[#48526](https://github.com/BerriAI/litellm/pull/48526)。Pillow 运行依赖继续保留。
- ~~**流式 tokens 统计在 chunk builder 里的那一半**~~　1.104.0 复核时确认上游 `_extract_usage_chunk` 已先归一化原生对象。`streaming_chunk_builder_utils.py` 交还上游，[回归测试](tests/unit/litellm_core_utils/test_streaming_chunk_builder_utils.py)保留。
- ~~**Responses 桥接层空 choices 防护**~~　1.103.1 起采用 [#34455](https://github.com/BerriAI/litellm/pull/34455)，保留[回归测试](tests/unit/responses/litellm_completion_transformation/test_empty_choices_streaming_iterator.py)。
- ~~**代管的上游 otel cache token 属性**~~　1.100.1 临时保留旧稳定线的 [#38716](https://github.com/BerriAI/litellm/pull/38716)。1.101.0 原生覆盖，`integrations/otel/` 交还上游。
- ~~**stop_sequences 转 stop**~~　1.99.1 已有 `b3e27a0bc30` 的映射。同步 1.100.1 时用 `93a48cfe872` 删除重复定义、白名单项及调用点。
- ~~**UI 会话 team sentinel 被当成已删除团队**~~　1.99 已有 `UI_TEAM_ID` 豁免，1.105.1 同步时再撤下已被覆盖的重复测试。
- ~~**Anthropic 适配层流式迭代器空 choices 防护**~~　[#35314](https://github.com/BerriAI/litellm/pull/35314) 在迭代入口统一处理空帧。1.98.0 同步时交还 `adapters/streaming_iterator.py`，保留转换器的独立防护。
- ~~**DeepSeek V4 原生模型注册和基础推理回填**~~　上游 [#30527](https://github.com/BerriAI/litellm/pull/30527) 和 [#28161](https://github.com/BerriAI/litellm/pull/28161) 已覆盖。1.99.1 起两份价表只多 Anthropic 镜像条目，裸名路由与 `thinking_blocks` 转换仍保留。
- ~~**DeepSeek 原生 Messages 端点注册和基础工具 type 过滤**~~　上游 [#28200](https://github.com/BerriAI/litellm/pull/28200) 已提供。具名工具白名单、嵌套 schema 和 400 重试仍由 fork 维护。
- ~~**Anthropic passthrough 非标准 SSE 帧健壮性**~~　[#26000](https://github.com/BerriAI/litellm/pull/26000) 经 [#30202](https://github.com/BerriAI/litellm/pull/30202) 进入上游。跳过结束帧和非 JSON 帧是日志重组逻辑，与空 choices 防护分开核对。

### 已撤回或迁移

- ~~**Claude 远程计数固定 30 秒或按图片大小延长**~~　`ec2296a6bcd` 曾按图片大小延长。现行插件统一为每次 120 秒，图片编码大小只用于诊断。
- ~~**正文清理定时任务沿用 90 天模板**~~　2026-11-22 切表后改为 30 天。旧目录单独保留，脚本独立运行的默认值仍为 90 天。
- ~~**Python 价格目录补缺**~~　1.113.1 移除 `get_model_cost_map.py` 旧实现及对应测试。补缺策略迁到 Rust，仍需维护。
- ~~**Claude 每轮生成前无条件远程计数**~~　`1fe2691bfa1` 取消逐次调用。~~仅本地检查~~ 随后由 `af0c9b74b36` 改为按阈值复核，~~700000 触发线~~ 在 `7115053d9da` 降为 500000。
- ~~**Router 和供应商层参数兼容拦截**~~　`bc0cbe644d0` 撤回 `07809f68f9e`，改由 `8eea27217d3` 的外部 guardrail 处理。
- ~~**核心请求准入与工具字段错误路径**~~　`db202571ce2` 撤回 `27e276c5112`、`0d923ebc042`。现由外置准入插件执行策略。1.115.1 移除最后一处冗余类型转换，`llms/openai/responses/transformation.py` 和上游一致。
- ~~**首次 Claude Code 审核放行实现**~~　`083960e2de5` 撤回初版。后续按协议分流和显式配置的版本仍在维护。
- ~~**tool_result_trailing_text 尾块注入**~~　`9b6520d687c` 移除插件、测试和示例注册。识图插件不再承担尾块处理。
- ~~**DeepSeek 400 后直接剥离 thinking**~~　`ce94690c133` 改为有条件修复历史再重试，保留已有可用块。
- ~~**首版 DeepSeek 工具 type 和推理回填**~~　4 月 29 日 `37135d686b1` 回滚 `6c00ca7534d` 和 `f9529cf97f`。后续的 V4 支持和上游 [#30745](https://github.com/BerriAI/litellm/pull/30745) 分开核查。

## 同步与发布记录

**2026-12-30 核对**　以 `v1.113.1` 和同步前的 `2117813d4c7` 区分稳定分支和 fork 的改动。发布标签对比 `v1.115.1` 有 97 个差异文件。核对镜像内 21 份 Python 和 JSON 文件、两个服务的 15 个挂载和原有 46 个部署 ID。隔离库完成迁移后，新旧代理都通过同一计费测试，每次模拟请求使用唯一响应 ID。

**2026-12-12 核对**　`v1.113.1-fork` 对比上游同版共 97 个差异文件，含 `litellm/` 下 32 个文件、两个外部组件目录 26 个、`tests/` 下 29 个、宿主机维护文件 4 个，以及根目录和工作流 6 个。两个运行容器的 22 个包内 Python 和 JSON 文件均与发布标签一致。另核对了 [v1.113.3](https://github.com/BerriAI/litellm/releases/tag/v1.113.3) 和 [上游 main 快照](https://github.com/BerriAI/litellm/commit/04f1b9478b7c52c3eb44930ea54b8b4d72d74a9f)，均未合入。前者有 9 个文件与 fork 改动重叠，按 `v1.113.1` 为基点试合无文本冲突。后者已拆分计价入口，升级时还需跟踪 [#56131](https://github.com/BerriAI/litellm/pull/56131) 和 [#57015](https://github.com/BerriAI/litellm/pull/57015)。

| 上游版本 | 合并与发布源码 | 实际切换及复核 |
|---|---|---|
| 1.115.1 | `bdd46ef41c7`，[发布 `a2986824dc9`](https://github.com/leikaiwei/litellm/actions/runs/52583543479) | 12-30 03:46 恢复就绪，探测中断 124 秒。17 项迁移完成，三个账本索引有效。管理界面、用量查询、Chat、Responses、Messages、流式和账本投递通过。 |
| 1.113.1 | `31c0164f822`，发布 `516d45d5d67` | 12-11 04:15 恢复就绪，中断 212 秒。36 项迁移完成。管理界面、用量查询、Chat、Responses、Messages 和计费投递通过。保留现场外置插件。 |
| 1.110.2 | `5dac8bb6f06`，[发布 `e3fc0f2e964`](https://github.com/leikaiwei/litellm/actions/runs/44879592469) | 11-21 17:03 主代理与 usage-api 已升级。8 项迁移完成，中断 132 秒。11-22 另行切换 SpendLogs，核对基础字段、视图和计费投递。 |
| 1.109.0 | `e891a995855`，[发布 `4972faa706f`](https://github.com/leikaiwei/litellm/actions/runs/43062709338) | 11-13 01:47 恢复就绪，中断约 138 秒。5 项迁移完成。Anthropic 路径迁到 `messages/native` 和 `messages/adapters`。 |
| 1.108.0 | `6cd9267c051`，后续 [patch.5](https://github.com/leikaiwei/litellm/actions/runs/42623399610) | 11-07 切换基础镜像及 patch.4，11-09 23:05 切换 patch.5。审核、图片依赖及上下文准入按镜像和挂载文件配套验收。 |
| 1.105.1 | `47c884c3198` | 10-18 完成切换，10-20 曾使用数组计数临时补丁。部署级 guardrail 保留上游的鉴权提取逻辑。 |
| 1.104.0 | `538b12c58d8` | 同步源码、迁移测试并撤掉 chunk builder 补丁。生产从 1.103.1 直接升级到 1.105.1。 |

<details>
<summary>历史镜像、插件变更和验收范围</summary>

**1.110.2**　镜像 `leikaiwei/litellm@sha256:64ad8228d4b35f23b9499c22c0d356494d6fe07445c1b96b881604ce1a65e51f`。新账本替换旧表及枚举，不能只回退镜像。11-21 开启 `latest_turn`，普通 Chat 精简为最后一轮可保留内容。11-22 的换表中断 469 秒，与代理升级分开统计。旧表已退役。同步启用有切表下界的 30 天正文清理。11-27 [图片计数时限调整](https://github.com/leikaiwei/litellm/commit/ec2296a6bcd215b70cc1c5456385cb5abcc78353)单独部署。之后现场插件增加按部署选择计数方式、统一超时和错误分流，12-12 一并同步回主分支。

**1.109.0**　镜像 `leikaiwei/litellm@sha256:d533be118fdf405b127ced8c87e3bbe76e57f9c37849a3588a94a90dc63f2ef2`。当时六个 Claude 部署的输入上限统一为 950000，隔离计数用例验证 949999 放行、950000 拒绝。11-13 至 11-15 仅替换外部插件，先取消逐次远程计数，再引入阈值复核与可信用量复用。曾有请求本地估算 524451、远程计数 776998、生成端实际报告 1003389，故触发线无法单独保证准确。11-15 切换后核对回调、哈希和限额，未另发付费请求。

**1.108.0**　基础镜像 `sha256:a677652db2903c8b637121e87b04a01721e236df9969e033865aba858bc0490a`。patch.1 和 patch.2 含已撤回的核心修改，patch.3 缺 Pillow，三者均未作为正式切换版本。patch.4 的 `aad820d4d01` 配套外置插件 `0b852acb03f`，镜像 `sha256:2338a4f06e9a5e1a92e4934bf965ea4630ab7aa07ade5e2935a62850328421c0`。审核启用 `client_only`，固定放行关闭。patch.5 源码 `3b0a3d4a6e9`，镜像 `sha256:30a88b8e23a89cce022ed042c54259b25ab99376cf910237fea58b6c9a17a4ee`。切换约 44 秒，八次普通及流式回放均命中目标，未触发重试或降级。此前两次仅换插件曾因客户端字段不兼容回滚。

**更早的记录**　[整理前的逐版说明和故障样本](https://github.com/leikaiwei/litellm/blob/fa07561e7c5/README.md)保留历次复现、临时部署、回归范围和当时的上游进展。旧路径、旧参数与历史候选镜像仅供追溯。

</details>

## 下次同步

先确认上游正式标签、上次合入的上游标签和 fork 发布标签。以下命令以本轮核对为例，直接比较两棵树，避免把不同稳定分支之间的差异算进 fork。

```bash
base=v1.115.1
release=v1.115.1-fork
git merge-base --is-ancestor "$base" "$release"
git diff --name-status "$base" "$release"
git diff --name-status "$release" HEAD
git diff --name-status
git log --all -i --grep='补丁\|回移\|撤回\|cache\|token.counter\|budget.window'
```

按文件与入口核对候选提交的 diff 和祖先关系。稳定分支回移可能更换提交号，需对照目标标签源码。发现同义实现时，把同一回归用例放到上游和 fork 分别跑，再决定保留哪一段。检查重复定义、调用点和参数白名单。移除时把对应部分移入删除线清单，注明版本、上游依据及保留的测试。

`1.113.1` 升级时两个独立分支均未合入，验收使用了现场文件。下次升级先记录同步前的 `main` 提交，合并后在候选分支核对祖先关系与文件内容。下例在同步上游前设置 `before`，其余命令在合并后执行。

```bash
before=$(git rev-parse main)
git merge-base --is-ancestor "$before" HEAD
git merge-base --is-ancestor a2a61ac66fc HEAD
git merge-base --is-ancestor b1156a32d4a HEAD
git diff --exit-code "$before" HEAD -- local_guardrails/request_admission.py \
  scripts/initialize_retention.py scripts/spend_log_body_retention.py \
  scripts/litellm-spend-log-body-retention.service scripts/litellm-spend-log-body-retention.timer
```

发现差异时逐项检查兼容性改动，不能直接用旧标签覆盖。以最终发布源码对照现场哈希，重跑[准入回归](local_guardrails/README.md#远程复核与本地计数)和[独立库清理回归](scripts/spend_log_body_retention.md#测试)。确认插件实际加载，保留清理窗口、状态和审计文件。业务镜像不负责分发这些文件。

价格目录、插件和镜像分别核对。重新编译内置目录，比较包内文件、挂载文件和独立分支。按校验结果分别记录源码、构建、部署与回滚状态，发布后再补实际中断、迁移和业务验收结果。

---

<h1 align="center">
        🚅 LiteLLM
    </h1>
    <p align="center">
        <p align="center">LiteLLM AI Gateway
        </p>
        <p align="center">Open Source AI Gateway for 100+ LLMs. Self-hosted. Enterprise-ready. Call any LLM in OpenAI format.</p>
        <p align="center">
        <a href="https://render.com/deploy?repo=https://github.com/BerriAI/litellm&amp;blueprintPath=litellm/deploy/render/render.yaml" target="_blank" rel="nofollow"><img src="https://render.com/images/deploy-to-render-button.svg" alt="Deploy to Render" height="40"></a>
        <a href="https://railway.com/deploy/RhvhdC?referralCode=7mRv9K&utm_medium=integration&utm_source=template&utm_campaign=generic"><img src="https://railway.com/button.svg" alt="Deploy on Railway" height="40"></a>
        <a href="https://console.aws.amazon.com/cloudshell/home" target="_blank" rel="nofollow"><img src="./.github/deploy-on-aws.png" alt="Deploy on AWS" height="40"></a>
        <a href="https://ssh.cloud.google.com/cloudshell/editor?cloudshell_git_repo=https%3A%2F%2Fgithub.com%2FBerriAI%2Fterraform-google-litellm&cloudshell_git_branch=v1.105.0&cloudshell_workspace=examples%2Fdefault&cloudshell_tutorial=TUTORIAL.md&cloudshell_image=gcr.io/ds-artifacts-cloudshell/deploystack_custom_image&shellonly=true" target="_blank" rel="nofollow"><img src="./.github/deploy-on-gcp.png" alt="Deploy on GCP" height="40"></a>
        </p>
    </p>
<h4 align="center"><a href="https://docs.litellm.ai/docs/simple_proxy" target="_blank">LiteLLM Proxy Server (AI Gateway)</a> | <a href="https://docs.litellm.ai/docs/enterprise#hosted-litellm-proxy" target="_blank"> Hosted Proxy</a> | <a href="https://litellm.ai/enterprise"target="_blank">Enterprise Tier</a> | <a href="https://www.litellm.ai/ai-gateway" target="_blank">Website</a></h4>
<h4 align="center">
    <a href="https://pypi.org/project/litellm/" target="_blank">
        <img src="https://img.shields.io/pypi/v/litellm.svg" alt="PyPI Version">
    </a>
    <a href="https://github.com/BerriAI/litellm" target="_blank">
        <img src="https://img.shields.io/github/stars/BerriAI/litellm.svg?style=social" alt="GitHub Stars">
    </a>
    <a href="https://www.ycombinator.com/companies/berriai">
        <img src="https://img.shields.io/badge/Y%20Combinator-W23-orange?style=flat-square" alt="Y Combinator W23">
    </a>
    <a href="https://wa.link/huol9n">
        <img src="https://img.shields.io/static/v1?label=Chat%20on&message=WhatsApp&color=success&logo=WhatsApp&style=flat-square" alt="Whatsapp">
    </a>
    <a href="https://discord.gg/wuPM9dRgDw">
        <img src="https://img.shields.io/static/v1?label=Chat%20on&message=Discord&color=blue&logo=Discord&style=flat-square" alt="Discord">
    </a>
    <a href="https://www.litellm.ai/support">
        <img src="https://img.shields.io/static/v1?label=Chat%20on&message=Slack&color=black&logo=Slack&style=flat-square" alt="Slack">
    </a>
    <a href="https://x.com/LiteLLM">
        <img src="https://img.shields.io/static/v1?label=Follow&amp;message=%40LiteLLM&amp;color=black&amp;logo=x&amp;style=flat-square" alt="Follow @LiteLLM on X">
    </a>
    <a href="https://codspeed.io/BerriAI/litellm?utm_source=badge">
        <img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed"/>
    </a>
</h4>

<img alt="LiteLLM AI Gateway" src="https://github.com/user-attachments/assets/c5ee0412-6fb5-4fb6-ab5b-bafae4209ca6" />

---

## What is LiteLLM

LiteLLM is an open source AI Gateway that gives you a single, unified interface to call 100+ LLM providers — OpenAI, Anthropic, Gemini, Bedrock, Azure, and more — using the OpenAI format.

Use it as a **Python SDK** for direct library integration, or deploy the **AI Gateway (Proxy Server)** as a centralized service for your team or organization.

[**Jump to LiteLLM Proxy (LLM Gateway) Docs**](https://docs.litellm.ai/docs/simple_proxy) <br>
[**Jump to Supported LLM Providers**](https://docs.litellm.ai/docs/providers)

---

## Why LiteLLM

Managing LLM calls across providers gets complicated fast — different SDKs, auth patterns, request formats, and error types for every model. LiteLLM removes that friction:

- **Unified API** — one interface for 100+ LLMs, no provider-specific SDK juggling
- **Drop-in OpenAI compatibility** — swap providers without rewriting your code
- **Production-ready gateway** — virtual keys, spend tracking, guardrails, load balancing, and an admin dashboard out of the box
- **8ms P95 latency** at 1k RPS ([benchmarks](https://docs.litellm.ai/docs/benchmarks))

### OSS Adopters

<table>
  <tr>
    <td><img height="60" alt="Stripe" src="https://github.com/user-attachments/assets/f7296d4f-9fbd-460d-9d05-e4df31697c4b" /></td>
    <td><img height="60" alt="image" src="https://github.com/user-attachments/assets/436fca71-988b-40bb-b5fe-8450c80fdbd0" /></td>
    <td><img height="60" alt="Google ADK" src="https://github.com/user-attachments/assets/caf270a2-5aee-45c4-8222-41a2070c4f19" /></td>
    <td><img height="60" alt="Greptile" src="https://github.com/user-attachments/assets/3db0ae72-0843-4005-a56d-bba1dde2193d" /></td>
    <td><img height="60" alt="OpenHands" src="https://github.com/user-attachments/assets/a6150c4c-149e-4cae-888b-8b92be6e003f" /></td>
    <td><h2>Netflix</h2></td>
    <td><img height="60" alt="OpenAI Agents SDK" src="https://github.com/user-attachments/assets/c02f7be0-8c2e-4d27-aea7-7c024bfaebc0" /></td>
  </tr>
</table>

---

## Features

<details open>
<summary><b>LLMs</b> - Call 100+ LLMs (Python SDK + AI Gateway)</summary>

[**All Supported Endpoints**](https://docs.litellm.ai/docs/supported_endpoints) - `/chat/completions`, `/responses`, `/embeddings`, `/images`, `/audio`, `/batches`, `/rerank`, `/a2a`, `/messages` and more.

### Python SDK

```shell
uv add litellm
```

An independent `litellm-core` distribution provides the Python SDK with the same
`import litellm` API and runtime dependencies. It has no optional extras, CLI entry
points, or bundled dashboard. Install one SDK distribution per environment because
`litellm` and `litellm-core` own overlapping Python files. Use `litellm` for the
proxy, CLI, and optional extras

Build and install core from this checkout while its release integration is pending:

```shell
python litellm/scripts/build_core_distribution.py --out-dir dist/core
python -m pip install dist/core/litellm_core-*.whl
```

The builder requires Git, `uv` and the Rust build toolchain. It reads the release version
from the root `pyproject.toml`, leaves source files unchanged, and produces a wheel
and a self-contained sdist in `dist/core`. Run installation in a fresh environment
without `litellm`

```python
from litellm import completion
import os

os.environ["OPENAI_API_KEY"] = "your-openai-key"
os.environ["ANTHROPIC_API_KEY"] = "your-anthropic-key"

# OpenAI
response = completion(model="openai/gpt-6.1-sol", messages=[{"role": "user", "content": "Hello!"}])

# Anthropic  
response = completion(model="anthropic/claude-sonnet-4-20250514", messages=[{"role": "user", "content": "Hello!"}])
```

### AI Gateway (Proxy Server)

[**Getting Started - E2E Tutorial**](https://docs.litellm.ai/docs/proxy/docker_quick_start) - Setup virtual keys, make your first request

```shell
uv tool install 'litellm[proxy]'
litellm --model gpt-6.1-sol
```

```python
import openai

client = openai.OpenAI(api_key="anything", base_url="http://0.0.0.0:4000")
response = client.chat.completions.create(
    model="gpt-6.1-sol",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

</details>

<details>
<summary><b>Auto Routing</b> - Choose a model for each prompt (Python SDK + AI Gateway)</summary>

### Python SDK

[**Docs: Autorouter SDK**](https://docs.litellm.ai/docs/autorouter_sdk)

Install with `uv add litellm` and set `OPENAI_API_KEY` for the models below.

```python
import asyncio
from litellm import Router

router = Router(model_list=[
    {"model_name": "fast", "litellm_params": {"model": "openai/gpt-6-luna"}},
    {"model_name": "capable", "litellm_params": {"model": "openai/gpt-6.1-sol"}},
    {"model_name": "auto", "litellm_params": {
        "model": "auto_router/complexity_router",
        "complexity_router_config": {
            "classifier_type": "heuristic",
            "tiers": {"SIMPLE": "fast", "MEDIUM": "fast",
                      "COMPLEX": "capable", "REASONING": "capable"},
            "return_raw_model_name": True,
        },
        "complexity_router_default_model": "capable",
    }},
])
response = asyncio.run(router.acompletion(
    model="auto", messages=[{"role": "user", "content": "What is 2+2?"}],
))
print(response.model, response.choices[0].message.content)
```

### AI Gateway (Proxy Server)

[**Create an Auto Router**](https://docs.litellm.ai/docs/auto_router/setup), then call its model name. Replace `auto` and the URL below with yours, and set `LITELLM_API_KEY` to your virtual key.

```shell
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

</details>

<details>
<summary><b>A2A</b> - Invoke A2A Agents (Python SDK + AI Gateway)</summary>

[**Supported Providers**](https://docs.litellm.ai/docs/a2a#add-a2a-agents) - LangGraph, Vertex AI Agent Engine, Azure AI Foundry, Bedrock AgentCore, Pydantic AI

### Python SDK - A2A Protocol

```python
from litellm.a2a_protocol import A2AClient
from a2a.types import SendMessageRequest, MessageSendParams
from uuid import uuid4

client = A2AClient(base_url="http://localhost:10001")

request = SendMessageRequest(
    id=str(uuid4()),
    params=MessageSendParams(
        message={
            "role": "user",
            "parts": [{"kind": "text", "text": "Hello!"}],
            "messageId": uuid4().hex,
        }
    )
)
response = await client.send_message(request)
```

### AI Gateway (Proxy Server)

**Step 1.** [Add your Agent to the AI Gateway](https://docs.litellm.ai/docs/a2a#adding-your-agent) — set `protocolVersion` to `1.0` or `0.3` per agent

**Step 2.** Call Agent via A2A SDK (requires `a2a-sdk>=1.1.0`)

```python
import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.types import Message, Part, Role, SendMessageRequest
from a2a.utils.constants import TransportProtocol
from uuid import uuid4

base_url = "http://localhost:4000/a2a/my-agent"  # LiteLLM proxy + agent name
headers = {"Authorization": "Bearer <your-master-key>"}    # LiteLLM master key or a virtual key

async with httpx.AsyncClient(headers=headers, timeout=60.0) as http_client:
    resolver = A2ACardResolver(httpx_client=http_client, base_url=base_url)
    agent_card = await resolver.get_agent_card()
    config = ClientConfig(
        httpx_client=http_client,
        streaming=False,
        supported_protocol_bindings=[TransportProtocol.JSONRPC, TransportProtocol.HTTP_JSON],
    )
    client = ClientFactory(config).create(agent_card)

    request = SendMessageRequest(
        message=Message(
            message_id=uuid4().hex,
            role=Role.ROLE_USER,
            parts=[Part(text="Hello!")],
        )
    )
    async for event in client.send_message(request):
        populated = event.ListFields()
        if populated and populated[0][0].name in ("message", "msg"):
            print("".join(getattr(p, "text", "") or "" for p in populated[0][1].parts))
```

[**Docs: A2A Agent Gateway**](https://docs.litellm.ai/docs/a2a)

</details>

<details>
<summary><b>MCP Tools</b> - Connect MCP servers to any LLM (Python SDK + AI Gateway)</summary>

### Python SDK - MCP Bridge

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from litellm import mcp_client
import litellm

server_params = StdioServerParameters(command="python", args=["mcp_server.py"])

async with stdio_client(server_params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()

        # Load MCP tools in OpenAI format
        tools = await mcp_client.load_mcp_tools(session=session, format="openai")

        # Use with any LiteLLM model
        response = await litellm.acompletion(
            model="gpt-6.1-sol",
            messages=[{"role": "user", "content": "What's 3 + 5?"}],
            tools=tools
        )
```

### AI Gateway - MCP Gateway

**Step 1.** [Add your MCP Server to the AI Gateway](https://docs.litellm.ai/docs/mcp#adding-your-mcp)

**Step 2.** Call MCP tools via `/chat/completions`

```bash
curl -X POST 'http://0.0.0.0:4000/v1/chat/completions' \
  -H 'Authorization: Bearer <your-master-key>' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-6.1-sol",
    "messages": [{"role": "user", "content": "Summarize the latest open PR"}],
    "tools": [{
      "type": "mcp",
      "server_url": "litellm_proxy/mcp/github",
      "server_label": "github_mcp",
      "require_approval": "never"
    }]
  }'
```

### Use with Cursor IDE

```json
{
  "mcpServers": {
    "LiteLLM": {
      "url": "http://localhost:4000/mcp/",
      "headers": {
        "x-litellm-api-key": "Bearer <your-master-key>"
      }
    }
  }
}
```

For MCP OAuth, an upstream may advertise dynamic client registration but refuse requests with HTTP 401 or 403. If the provider requires a pre-registered OAuth app, configure its `credentials.client_id` and, when required, `credentials.client_secret` on the MCP server. This skips dynamic registration in the gateway sign-in flow. The provider must approve the app for MCP access; reaching its authorization page does not establish that login or tool calls will succeed

[**Docs: MCP Gateway**](https://docs.litellm.ai/docs/mcp)

</details>

<details>
<summary><b>Agents</b> - Run Claude Code, Codex, OpenCode, pi or Deep Agents on any model (Python SDK)</summary>

### Python SDK - Agents

```python
import litellm
from litellm import Harness, sandbox

result = litellm.agent(
    Harness.CLAUDE_CODE,  # or Harness.CODEX, Harness.OPENCODE, Harness.PI, Harness.DEEPAGENTS
    "Find why tests/test_router.py is flaky and fix it.",
    sandbox=sandbox.local("./repo"),
    model="litellm_proxy/claude-sonnet-4-5",  # a model group on your AI Gateway
)

print(result.text, result.cost, [f.path for f in result.files])
```

Set `LITELLM_PROXY_API_BASE` and `LITELLM_PROXY_API_KEY` and every model call the agent makes goes through your AI Gateway, tagged `harness,claude_code`. Drop the `litellm_proxy/` prefix to call a provider directly. Install `starlette uvicorn` plus the agent's CLI (`claude`, `codex`, `opencode` or `pi`), or `deepagents langchain-litellm` for Deep Agents.

[**Docs: Agent Harnesses**](https://docs.litellm.ai/docs/harness)

Use `litellm.agent_eval(tasks, targets, trials=3)` to compare harness and model targets with typed tasks and success checks. If your runner already schedules cases, use `await litellm.aagent_eval_attempt(task, target, trial=trial, suite_id=run_id)` for each attempt. It returns the same `EvalRun` used by the suite, including the agent result, check, usage and costs. Both paths prepare a fresh workspace, run setup, execute the agent, grade its output and clean up. Your runner owns concurrency, progress, checkpoint storage and resuming unfinished attempts.

</details>

### Supported Providers ([Website Supported Models](https://models.litellm.ai/) | [Docs](https://docs.litellm.ai/docs/providers))

| Provider                                                                            | `/chat/completions` | `/messages` | `/responses` | `/embeddings` | `/image/generations` | `/audio/transcriptions` | `/audio/speech` | `/moderations` | `/batches` | `/rerank` |
|-------------------------------------------------------------------------------------|---------------------|-------------|--------------|---------------|----------------------|-------------------------|-----------------|----------------|-----------|-----------|
| [Abliteration (`abliteration`)](https://docs.litellm.ai/docs/providers/abliteration) | ✅ |  |  |  |  |  |  |  |  |  |
| [AI/ML API (`aiml`)](https://docs.litellm.ai/docs/providers/aiml) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |
| [AI21 (`ai21`)](https://docs.litellm.ai/docs/providers/ai21) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [AI21 Chat (`ai21_chat`)](https://docs.litellm.ai/docs/providers/ai21) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Aleph Alpha](https://docs.litellm.ai/docs/providers/aleph_alpha) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Amazon Nova](https://docs.litellm.ai/docs/providers/amazon_nova) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Anthropic (`anthropic`)](https://docs.litellm.ai/docs/providers/anthropic) | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |  |
| [Anthropic Text (`anthropic_text`)](https://docs.litellm.ai/docs/providers/anthropic) | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |  |
| [Anyscale](https://docs.litellm.ai/docs/providers/anyscale) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [AssemblyAI (`assemblyai`)](https://docs.litellm.ai/docs/pass_through/assembly_ai) | ✅ | ✅ | ✅ |  |  | ✅ |  |  |  |  |
| [Auto Router (`auto_router`)](https://docs.litellm.ai/docs/proxy/auto_routing) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [AWS - Bedrock (`bedrock`)](https://docs.litellm.ai/docs/providers/bedrock) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [AWS - Sagemaker (`sagemaker`)](https://docs.litellm.ai/docs/providers/aws_sagemaker) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [Azure (`azure`)](https://docs.litellm.ai/docs/providers/azure) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| [Azure AI (`azure_ai`)](https://docs.litellm.ai/docs/providers/azure_ai) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| [Azure Text (`azure_text`)](https://docs.litellm.ai/docs/providers/azure) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [Baseten (`baseten`)](https://docs.litellm.ai/docs/providers/baseten) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Bytez (`bytez`)](https://docs.litellm.ai/docs/providers/bytez) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cerebras (`cerebras`)](https://docs.litellm.ai/docs/providers/cerebras) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Clarifai (`clarifai`)](https://docs.litellm.ai/docs/providers/clarifai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [CLF AI Gateway (`clf_ai_gateway`)](https://docs.litellm.ai/docs/providers/clf_ai_gateway) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cloudflare AI Workers (`cloudflare`)](https://docs.litellm.ai/docs/providers/cloudflare_workers) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Codestral (`codestral`)](https://docs.litellm.ai/docs/providers/codestral) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cognition (`cognition`)](https://docs.litellm.ai/docs/providers/cognition) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cohere (`cohere`)](https://docs.litellm.ai/docs/providers/cohere) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [Cohere Chat (`cohere_chat`)](https://docs.litellm.ai/docs/providers/cohere) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [CometAPI (`cometapi`)](https://docs.litellm.ai/docs/providers/cometapi) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [CompactifAI (`compactifai`)](https://docs.litellm.ai/docs/providers/compactifai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [CoralBricks (`coralbricks`)](https://docs.litellm.ai/docs/providers/coralbricks) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Custom (`custom`)](https://docs.litellm.ai/docs/providers/custom_llm_server) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Custom OpenAI (`custom_openai`)](https://docs.litellm.ai/docs/providers/openai_compatible) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [Dashscope (`dashscope`)](https://docs.litellm.ai/docs/providers/dashscope) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [Databricks (`databricks`)](https://docs.litellm.ai/docs/providers/databricks) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [DataRobot (`datarobot`)](https://docs.litellm.ai/docs/providers/datarobot) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Deepgram (`deepgram`)](https://docs.litellm.ai/docs/providers/deepgram) | ✅ | ✅ | ✅ |  |  | ✅ |  |  |  |  |
| [DeepInfra (`deepinfra`)](https://docs.litellm.ai/docs/providers/deepinfra) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Deepseek (`deepseek`)](https://docs.litellm.ai/docs/providers/deepseek) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Eden AI (`edenai`)](https://docs.litellm.ai/docs/providers/edenai) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |
| [ElevenLabs (`elevenlabs`)](https://docs.litellm.ai/docs/providers/elevenlabs) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ |  |  |  |
| [EmpirioLabs AI (`empiriolabs`)](https://docs.litellm.ai/docs/providers/empiriolabs) | ✅ |  | ✅ |  |  |  |  |  |  |  |
| [Empower (`empower`)](https://docs.litellm.ai/docs/providers/empower) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [eu/jev Decisions API (`eu_jev`)](https://docs.litellm.ai/docs/pass_through/eu_jev) |  |  |  |  |  |  |  |  |  |  |
| [Fal AI (`fal_ai`)](https://docs.litellm.ai/docs/providers/fal_ai) | ✅ | ✅ | ✅ |  | ✅ |  |  |  |  |  |
| [Featherless AI (`featherless_ai`)](https://docs.litellm.ai/docs/providers/featherless_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Fireworks AI (`fireworks_ai`)](https://docs.litellm.ai/docs/providers/fireworks_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [FriendliAI (`friendliai`)](https://docs.litellm.ai/docs/providers/friendliai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Galadriel (`galadriel`)](https://docs.litellm.ai/docs/providers/galadriel) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [GitHub Copilot (`github_copilot`)](https://docs.litellm.ai/docs/providers/github_copilot) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [GitHub Models (`github`)](https://docs.litellm.ai/docs/providers/github) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Gnani (`gnani`)](https://docs.litellm.ai/docs/providers/gnani) |  |  |  |  |  | ✅ |  |  |  |  |
| Google - PaLM | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Google - Vertex AI (`vertex_ai`)](https://docs.litellm.ai/docs/providers/vertex) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |
| [Google AI Studio - Gemini (`gemini`)](https://docs.litellm.ai/docs/providers/gemini) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [GradientAI (`gradient_ai`)](https://docs.litellm.ai/docs/providers/gradient_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Groq AI (`groq`)](https://docs.litellm.ai/docs/providers/groq) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Heroku (`heroku`)](https://docs.litellm.ai/docs/providers/heroku) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Hosted VLLM (`hosted_vllm`)](https://docs.litellm.ai/docs/providers/vllm) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Huggingface (`huggingface`)](https://docs.litellm.ai/docs/providers/huggingface) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [Hyperbolic (`hyperbolic`)](https://docs.litellm.ai/docs/providers/hyperbolic) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [IBM - Watsonx.ai (`watsonx`)](https://docs.litellm.ai/docs/providers/watsonx) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [Infinity (`infinity`)](https://docs.litellm.ai/docs/providers/infinity) |  |  |  | ✅ |  |  |  |  |  |  |
| [Jina AI (`jina_ai`)](https://docs.litellm.ai/docs/providers/jina_ai) |  |  |  | ✅ |  |  |  |  |  |  |
| [Lambda AI (`lambda_ai`)](https://docs.litellm.ai/docs/providers/lambda_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Lemonade (`lemonade`)](https://docs.litellm.ai/docs/providers/lemonade) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [LiteLLM Proxy (`litellm_proxy`)](https://docs.litellm.ai/docs/providers/litellm_proxy) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |
| [Llamafile (`llamafile`)](https://docs.litellm.ai/docs/providers/llamafile) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [LM Studio (`lm_studio`)](https://docs.litellm.ai/docs/providers/lm_studio) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| Maritalk (`maritalk`) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Meta - Llama API (`meta_llama`)](https://docs.litellm.ai/docs/providers/meta_llama) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Mistral AI API (`mistral`)](https://docs.litellm.ai/docs/providers/mistral) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| ModelScope (`modelscope`) | ✅ | ✅ | ✅ |  | ✅ |  |  |  |  |  |
| [Moonshot (`moonshot`)](https://docs.litellm.ai/docs/providers/moonshot) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Morph (`morph`)](https://docs.litellm.ai/docs/providers/morph) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Nace (`nace`)](https://console.nace.ai/docs/drex) |  |  |  |  |  |  |  |  |  |  |
| [Nebius AI Studio (`nebius`)](https://docs.litellm.ai/docs/providers/nebius) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [NLP Cloud (`nlp_cloud`)](https://docs.litellm.ai/docs/providers/nlp_cloud) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Novita AI (`novita`)](https://novita.ai/models/llm?utm_source=github_litellm&utm_medium=github_readme&utm_campaign=github_link) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Nscale (`nscale`)](https://docs.litellm.ai/docs/providers/nscale) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Nvidia NIM (`nvidia_nim`)](https://docs.litellm.ai/docs/providers/nvidia_nim) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [OCI (`oci`)](https://docs.litellm.ai/docs/providers/oci) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Ollama (`ollama`)](https://docs.litellm.ai/docs/providers/ollama) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [Ollama Chat (`ollama_chat`)](https://docs.litellm.ai/docs/providers/ollama) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Oobabooga (`oobabooga`)](https://docs.litellm.ai/docs/providers/openai_compatible) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [OpenAI (`openai`)](https://docs.litellm.ai/docs/providers/openai) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| [OpenAI-like (`openai_like`)](https://docs.litellm.ai/docs/providers/openai_compatible) |  |  |  | ✅ |  |  |  |  |  |  |
| [OpenRouter (`openrouter`)](https://docs.litellm.ai/docs/providers/openrouter) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [OVHCloud AI Endpoints (`ovhcloud`)](https://docs.litellm.ai/docs/providers/ovhcloud) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Parallel AI (`parallel_ai`)](https://docs.litellm.ai/docs/search/parallel_ai) |  |  |  |  |  |  |  |  |  |  |
| [Perplexity AI (`perplexity`)](https://docs.litellm.ai/docs/providers/perplexity) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Perplexity Orchestrator (`perplexity_orchestrator`)](https://docs.litellm.ai/docs/providers/perplexity_orchestrator) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Petals (`petals`)](https://docs.litellm.ai/docs/providers/petals) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| Pinstripes (`pinstripes`) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Predibase (`predibase`)](https://docs.litellm.ai/docs/providers/predibase) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Qianwen AI Platform (`qwen_ai_platform`)](https://docs.litellm.ai/docs/providers/qwencloud) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  | ✅ |
| [QwenCloud (`qwencloud`)](https://docs.litellm.ai/docs/providers/qwencloud) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  | ✅ |
| [Recraft (`recraft`)](https://docs.litellm.ai/docs/providers/recraft) |  |  |  |  | ✅ |  |  |  |  |  |
| [Replicate (`replicate`)](https://docs.litellm.ai/docs/providers/replicate) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Sagemaker Chat (`sagemaker_chat`)](https://docs.litellm.ai/docs/providers/aws_sagemaker) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| Sail (`sail`) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Sambanova (`sambanova`)](https://docs.litellm.ai/docs/providers/sambanova) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [ScaleDown (`scaledown`)](https://docs.litellm.ai/docs/providers/scaledown) | ✅ |  |  |  |  |  |  |  |  |  |
| [Snowflake (`snowflake`)](https://docs.litellm.ai/docs/providers/snowflake) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Strands Decider (`strands_decider`)](https://docs.litellm.ai/docs/providers) |  |  |  |  |  |  |  |  |  |  |
| [Text Completion Codestral (`text-completion-codestral`)](https://docs.litellm.ai/docs/providers/codestral) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Text Completion OpenAI (`text-completion-openai`)](https://docs.litellm.ai/docs/providers/text_completion_openai) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [Together AI (`together_ai`)](https://docs.litellm.ai/docs/providers/togetherai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Topaz (`topaz`)](https://docs.litellm.ai/docs/providers/topaz) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Triton (`triton`)](https://docs.litellm.ai/docs/providers/triton-inference-server) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Typesafe Decisions API (`typesafe`)](https://docs.litellm.ai/docs/providers) |  |  |  |  |  |  |  |  |  |  |
| [V0 (`v0`)](https://docs.litellm.ai/docs/providers/v0) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Vercel AI Gateway (`vercel_ai_gateway`)](https://docs.litellm.ai/docs/providers/vercel_ai_gateway) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [VLLM (`vllm`)](https://docs.litellm.ai/docs/providers/vllm) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Volcengine (`volcengine`)](https://docs.litellm.ai/docs/providers/volcano) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [VoyageAI by MongoDB (`voyage`)](https://docs.litellm.ai/docs/providers/voyage) |  |  |  | ✅ |  |  |  |  |  |  |
| [WandB Inference (`wandb`)](https://docs.litellm.ai/docs/providers/wandb_inference) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Watsonx Text (`watsonx_text`)](https://docs.litellm.ai/docs/providers/watsonx) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [xAI (`xai`)](https://docs.litellm.ai/docs/providers/xai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Xinference (`xinference`)](https://docs.litellm.ai/docs/providers/xinference) |  |  |  | ✅ |  |  |  |  |  |  |
| [ZeroGPU (`zerogpu`)](https://docs.litellm.ai/docs/providers/zerogpu) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |

[**Read the Docs**](https://docs.litellm.ai/docs/)

---

## Get Started

You can use LiteLLM through either the Proxy Server or Python SDK. Both give you a unified interface to access multiple LLMs (100+ LLMs). Choose the option that best fits your needs:

<table style={{width: '100%', tableLayout: 'fixed'}}>
<thead>
<tr>
<th style={{width: '14%'}}></th>
<th style={{width: '43%'}}><strong><a href="https://docs.litellm.ai/docs/simple_proxy">LiteLLM AI Gateway</a></strong></th>
<th style={{width: '43%'}}><strong><a href="https://docs.litellm.ai/docs/python_sdk">LiteLLM Python SDK</a></strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style={{width: '14%'}}><strong>Use Case</strong></td>
<td style={{width: '43%'}}>Central service (LLM Gateway) to access multiple LLMs</td>
<td style={{width: '43%'}}>Use LiteLLM directly in your Python code</td>
</tr>
<tr>
<td style={{width: '14%'}}><strong>Who Uses It?</strong></td>
<td style={{width: '43%'}}>Gen AI Enablement / ML Platform Teams</td>
<td style={{width: '43%'}}>Developers building LLM projects</td>
</tr>
<tr>
<td style={{width: '14%'}}><strong>Key Features</strong></td>
<td style={{width: '43%'}}>Centralized API gateway with authentication and authorization, multi-tenant cost tracking and spend management per project/user, per-project customization (logging, guardrails, caching), virtual keys for secure access control, admin dashboard UI for monitoring and management</td>
<td style={{width: '43%'}}>Direct Python library integration in your codebase, Router with retry/fallback logic across multiple deployments (e.g. Azure/OpenAI) - <a href="https://docs.litellm.ai/docs/routing">Router</a>, application-level load balancing and cost tracking, exception handling with OpenAI-compatible errors, observability callbacks (Lunary, MLflow, Langfuse, etc.)</td>
</tr>
</tbody>
</table>

**Stable Release:** Use docker images with the `-stable` tag. These have undergone 12 hour load tests, before being published. [More information about the release cycle here](https://docs.litellm.ai/docs/proxy/release_cycle)

Support for more providers. Missing a provider or LLM Platform, raise a [feature request](https://github.com/BerriAI/litellm/issues/new?assignees=&labels=enhancement&projects=&template=feature_request.yml&title=%5BFeature%5D%3A+).

### Deploy on AWS or GCP with Terraform

Run the LiteLLM proxy as a production-ready componentized stack (gateway, backend, UI on separate services; managed Postgres + Redis + object store) using the published Terraform modules. Both modules are on the [public Terraform Registry](https://registry.terraform.io/namespaces/BerriAI) — no auth needed.

#### AWS — ECS Fargate + Aurora + ElastiCache + ALB

[![Launch in AWS CloudShell](https://img.shields.io/badge/Launch-AWS_CloudShell-FF9900?logo=amazon-aws&logoColor=white)](https://console.aws.amazon.com/cloudshell/home) — opens an in-browser shell, already authenticated to your AWS account. Once inside, run:

```bash
git clone https://github.com/BerriAI/litellm.git
cd litellm/litellm/deploy/terraform/litellm/aws/examples/default
cp terraform.tfvars.example terraform.tfvars   # edit region/tenant/env
terraform init && terraform apply
```

[Module page →](https://registry.terraform.io/modules/BerriAI/litellm/aws/latest)

Or call the module from your own root config:

```hcl
# main.tf
terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.60" }
  }
}

provider "aws" {
  region = "us-west-2"
}

module "litellm" {
  source  = "BerriAI/litellm/aws"
  version = "~> 1.89"

  region = "us-west-2"
  azs    = ["us-west-2a", "us-west-2b"]
  tenant = "acme"
  env    = "prod"

  # Production: provide an ACM cert. Without one, set allow_plaintext_alb = true
  # (dev/trial only).
  # acm_certificate_arn = "arn:aws:acm:us-west-2:111122223333:certificate/..."
  allow_plaintext_alb = true
}

output "litellm_url" {
  value = module.litellm.alb_dns_name
}
```

```bash
terraform init
terraform apply
```

Provider API keys live in AWS Secrets Manager; reference ARNs via `gateway_extra_secrets`. Full input list and architecture diagram on the [registry page](https://registry.terraform.io/modules/BerriAI/litellm/aws/latest?tab=inputs).

#### GCP — Cloud Run + Cloud SQL + Memorystore + HTTPS LB

[![Open in Cloud Shell](https://gstatic.com/cloudssh/images/open-btn.png)](https://ssh.cloud.google.com/cloudshell/editor?cloudshell_git_repo=https%3A%2F%2Fgithub.com%2FBerriAI%2Fterraform-google-litellm&cloudshell_git_branch=v1.105.0&cloudshell_workspace=examples%2Fdefault&cloudshell_tutorial=TUTORIAL.md&cloudshell_image=gcr.io/ds-artifacts-cloudshell/deploystack_custom_image&shellonly=true)

Real 1-click. Opens Cloud Shell, clones the [terraform-google-litellm](https://github.com/BerriAI/terraform-google-litellm) module mirror at the latest stable release (a small download instead of the full litellm repo), and walks you through `terraform apply` via a built-in [DeployStack tutorial](./litellm/deploy/terraform/litellm/gcp/examples/default/TUTORIAL.md). Pick the project, the tutorial sets up the Artifact Registry remote repo, writes `terraform.tfvars` from your answers, and runs apply

[Module page →](https://registry.terraform.io/modules/BerriAI/litellm/google/latest)

To call the module from your own config instead, Cloud Run can't pull from `ghcr.io` directly, so first set up a one-time Artifact Registry remote repo backed by GHCR:

```bash
gcloud artifacts repositories create litellm \
  --location=us-central1 \
  --repository-format=docker \
  --mode=remote-repository \
  --remote-docker-repo=https://ghcr.io \
  --project=my-gcp-project
```

Then:

```hcl
# main.tf
terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google      = { source = "hashicorp/google",      version = "~> 6.10" }
    google-beta = { source = "hashicorp/google-beta", version = "~> 6.10" }
  }
}

provider "google"      { project = "my-gcp-project"; region = "us-central1" }
provider "google-beta" { project = "my-gcp-project"; region = "us-central1" }

module "litellm" {
  source  = "BerriAI/litellm/google"
  version = "~> 1.89"

  project_id = "my-gcp-project"
  region     = "us-central1"
  tenant     = "acme"
  env        = "prod"

  # Replace my-gcp-project with your GCP project ID (same value as project_id above).
  image_registry = "us-central1-docker.pkg.dev/my-gcp-project/litellm/berriai"

  # Production: provide DNS already pointing at the LB IP for Google-managed certs.
  # Without one, set allow_plaintext_lb = true (dev/trial only).
  # lb_domains         = ["proxy.example.com"]
  allow_plaintext_lb = true
}

output "litellm_url" {
  value = module.litellm.load_balancer_url
}
```

```bash
terraform init
terraform apply
```

Provider API keys live in Secret Manager; reference resource IDs (e.g. `projects/my-gcp-project/secrets/openai-api-key`) via `gateway_extra_secrets`. Full input list and architecture diagram on the [registry page](https://registry.terraform.io/modules/BerriAI/litellm/google/latest?tab=inputs).

#### Both stacks include

- The full componentized split (gateway / backend / UI as independent services)
- Managed Postgres (writer + reader) and Redis
- Versioned object store for proxy state + file uploads
- An auto-generated `LITELLM_MASTER_KEY` in your cloud's secret manager
- A one-off migration job that runs `prisma migrate deploy` before the proxy starts
- The same `proxy_config` surface as the [Helm chart](./litellm/deploy/helm/litellm/) — pass YAML as a typed map

The Terraform modules live at [`litellm/deploy/terraform/litellm/aws/`](./litellm/deploy/terraform/litellm/aws/) and [`litellm/deploy/terraform/litellm/gcp/`](./litellm/deploy/terraform/litellm/gcp/) in this repo; the registry entries are read-only mirrors updated on each release.

### Run in Developer Mode
#### Services
1. Setup .env file in root
2. Run dependent services `docker compose -f litellm/deploy/compose/docker-compose.yml up db prometheus`

#### Backend
1. Run `make bootstrap`
2. Start proxy backend: `uv run python litellm/proxy/proxy_cli.py`

#### Frontend
1. Navigate to `litellm/ui/litellm-dashboard` (dependencies were already installed w/ `make bootstrap`)
2. Start dashboard: `npm run dev`

### Verify Docker Image Signatures

All LiteLLM Docker images published to GHCR are signed with [cosign](https://docs.sigstore.dev/cosign/). Releases published since November 15, 2026 use keyless signing tied to our release workflow:

```bash
cosign verify \
  --certificate-identity https://github.com/BerriAI/project-releaser/.github/workflows/release.yml@refs/heads/main \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  ghcr.io/berriai/litellm:<release-tag>
```

Replace `<release-tag>` with the version you are deploying. Older releases are signed with a key and verify with the `cosign.pub` from the commit that introduced it. See [Release Signing](.github/SECURITY.md#release-signing) for those commands.

---

# Enterprise
For companies that need better security, user management and professional support

[Get an Enterprise License](https://litellm.ai/enterprise)
[Talk to founders](https://enterprise.litellm.ai/demo)

This covers:
- ✅ **Features under the [LiteLLM Commercial License](https://docs.litellm.ai/docs/enterprise):**
- ✅ **Feature Prioritization**
- ✅ **Custom Integrations**
- ✅ **Professional Support - Dedicated discord + slack**
- ✅ **Custom SLAs**
- ✅ **Secure access with Single Sign-On**

# Contributing

We welcome contributions to LiteLLM! Whether you're fixing bugs, adding features, or improving documentation, we appreciate your help.

If you want to work closely with our team, check out [LiteLLM OSS Champions](https://www.litellm.ai/champions), our program for trusted OSS contributors with their own Slack channel and a voice in the roadmap

## Quick Start for Contributors

This requires uv to be installed.

```bash
git clone https://github.com/BerriAI/litellm.git
cd litellm
make install-dev    # Install development dependencies
make format         # Format your code
make lint           # Run all linting checks
make test-unit      # Run unit tests
make format-check   # Check formatting only
```

For detailed contributing guidelines, see [CONTRIBUTING.md](.github/CONTRIBUTING.md).

> **📖 Contributing to documentation?** The LiteLLM docs have moved to a separate repository: [BerriAI/litellm-docs](https://github.com/BerriAI/litellm-docs). Please open doc PRs there. Docs are served at [docs.litellm.ai](https://docs.litellm.ai).

## Code Quality / Linting

LiteLLM follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).

Our automated checks include:
- **Ruff** for formatting, linting, and code quality
- **basedpyright** for type checking
- **Circular import detection**
- **Import safety checks**


All these checks must pass before your PR can be merged.


# Support / talk with founders

- [Schedule Demo 👋](https://calendly.com/d/4mp-gd3-k5k/berriai-1-1-onboarding-litellm-hosted-version)
- [Community Discord 💭](https://discord.gg/wuPM9dRgDw)
- [Community Slack 💭](https://www.litellm.ai/support)
- Our emails ✉️ ishaan@berri.ai / krrish@berri.ai

# Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

<a href="https://github.com/BerriAI/litellm/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=BerriAI/litellm" />
</a>
