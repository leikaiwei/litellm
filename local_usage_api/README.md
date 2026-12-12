# 虚拟 key 自查用量

同一个 user_id 下的多把虚拟 key 需要分开统计。这个独立服务按调用方提交的 key 查询今天与近 7 天的
Prometheus 指标，无需给 key 增加管理接口权限，也不读写 LiteLLM 数据库。

使用与当前代理源码配套的项目测试环境运行

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True .venv/bin/python -m pytest local_usage_api/ -q
```

## 用法

```bash
curl -fsS -H "Authorization: Bearer $LITELLM_API_KEY" "$USAGE_API_URL/usage"
```

```json
{
  "as_of": "2026-09-17T13:45:00+08:00",
  "today": {"since": "2026-09-17T00:00:00+08:00", "requests": 1200, "tokens": 98000000, "spend": 12.3456},
  "last_7_days": {"since": "2026-09-11T00:00:00+08:00", "requests": 6800, "tokens": 520000000, "spend": 70.5}
}
```

- `today` 从中国时间当天 00:00 算起，`last_7_days` 是含今天在内的 7 个中国自然日
- 未提供 Bearer 凭据时直接拒绝。服务不向代理验证 key 状态，查不到对应时间序列时三项均为 0
- Prometheus 连接失败、超时或返回 HTTP 错误时，整个查询返回 502

## 原理

确认 [LiteLLM 上报的 Prometheus 指标](https://docs.litellm.ai/docs/proxy/prometheus) 保留
`hashed_api_key` 标签，值为 `sha256(明文 key)`，与 LiteLLM 的 `hash_token`
以及 DB 里 `LiteLLM_VerificationToken.token` 相同（生产实测对上过）。服务收到明文 key 后本地算 hash，对下面三个指标各查一次
`sum(increase(<metric>{hashed_api_key="<hash>"}[<窗口>s]))`，两个窗口共 6 条并发发出

| 字段 | 指标 |
|---|---|
| `requests` | `litellm_proxy_total_requests_metric_total`（含失败请求） |
| `tokens` | `litellm_total_tokens_metric_total` |
| `spend` | `litellm_spend_metric_total` |

服务总是对 Bearer 值计算一次 SHA-256，发给 Prometheus 的查询只带哈希。
用明文 key 发起查询时走受信任的 HTTPS 入口，避免将请求头写入访问日志。

## 口径

请求数和 token 取整，费用保留四位小数。服务直接聚合 LiteLLM 上报的 token 和费用，不重新定价或拆分缓存。
v1.113.1 的 [Prometheus 回调](../litellm/integrations/prometheus.py) 会单独累计部分已计费的失败请求。
需要核对单笔费用时，按请求查看代理的计费明细和账本投递状态。

Prometheus 的 [`increase()`](https://prometheus.io/docs/prometheus/latest/querying/functions/#increase)
按采样点估算窗口内增量，首次采样前的请求可能漏算。保留期应覆盖整个查询窗口。
2026-09-15 曾将全部 52 把 key 汇总后与 `LiteLLM_DailyUserSpend` 对账，当日三项总量差异均在 1% 内。
个别 key 的差异可能更大，这次对账不保证其他日期的精度。

## 性能

2026-09-17 在生产实测，单个 key 查 7 天窗口、3 个指标并发：普通 key 约 40ms；请求量最大的几把 key 冷查询 0.25 到 1.3 秒，
热查询 40 到 120ms。今天窗口都在几毫秒内

## 生产部署

~~独立固定在 `v1.99.1-fork`，升级主代理时保持旧镜像~~　2026-12-11 升级到
[`v1.113.1-fork`](../README.md) 时，主代理和 `usage-api` 一起切换到同一镜像 digest。
两个服务仍各自声明镜像。下次升级时同时核对两项，另行核对只读挂载的 [`usage_api.py`](usage_api.py)。

在 Compose 文件同目录放置 `usage_api.py`，确保镜像运行用户可读。将以下服务合入已有的 `services`。
示例通过 Compose 内网访问 Prometheus，无需为本服务改动 Prometheus 的宿主机端口。

```yaml
services:
  usage-api:
    image: leikaiwei/litellm@sha256:b55889c74c979f0aaba6486ab8440b7817f3a21916ab27ab657cceef1f167a8d
    restart: unless-stopped
    entrypoint: ["/app/.venv/bin/uvicorn", "--factory", "usage_api:build_app", "--app-dir", "/opt/usage_api", "--host", "0.0.0.0", "--port", "4100"]
    environment:
      PROMETHEUS_URL: http://prometheus:9090
    volumes:
      - ./usage_api.py:/opt/usage_api/usage_api.py:ro
    ports:
      - "4100:4100"
```

若只更新用量服务，先确认 Prometheus 可达，再运行
[`docker compose up -d --no-deps usage-api`](https://docs.docker.com/reference/cli/docker/compose/up/)。
分别用无凭据和近期有用量的 key 检查 `/usage`。2026-12-11 切换后，无凭据返回 401，
带凭据返回 200，响应含 `today` 和 `last_7_days`。回滚时同时复核旧镜像和挂载脚本。
