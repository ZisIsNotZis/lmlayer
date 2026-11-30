<div align="right"><a href="README.md">English</a> | 简体中文</div>

<p align="center">
  <img src="assets/logo.svg" alt="lmlayer" width="560">
</p>

# lmlayer

**保留你的模型服务，补上它缺的那一层。**

`lmlayer` 是一个开箱即用的 OpenAI 兼容代理。它把安全校验、服务端会话记忆、自动 RAG、工具沙箱、Token 配额和公平调度放在任意 LLM 服务前面——llama.cpp、vLLM、SGLang、TGI、Ollama，或任何讲 OpenAI API 的服务都可以。上游服务一行都不用改。

## 为什么需要 lmlayer

大多数 OpenAI 兼容服务只负责“把模型跑起来”。真正围绕模型的运行层——持久会话、输入输出安全、检索增强、工具隔离、按用户计费、公平排队——通常要自己补。`lmlayer` 把这一层放在协议边界上，现有 OpenAI 客户端可以继续照常使用。

## 快速开始

**单应用接入。** 把代理放在应用或网关后面，通过回环接口访问。网关先认证用户，再写入已认证的 `x-user-id`。按应用需求开启接口和功能。下面的启动命令关闭部署工具、联网搜索和应用回调。 [接入与复验](docs/first-application.md)

需要 Python 3.11+ 和至少一个 OpenAI 兼容上游。PostgreSQL + pgvector 是可选的；未设置 `DB` 时，`lmlayer` 会使用内存中的 NumPy 后端。如显式开启部署侧的标准 `python` 或 `bash` 工具，需要 Docker。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
TOOL= SEARCH_URL= APP_TOOL_URL= uvicorn app:app --host 127.0.0.1 --port 8000
```

默认配置下，对话、嵌入和重排上游分别位于 `http://localhost:8080`、`:8081`、`:8082`。要换成别的地址，设置 `MODEL`：

```bash
MODEL='{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}},"qwenEmb":{"cost":0,"instances":{"http://localhost:8081":1},"embedding":true},"qwenRank":{"cost":0,"instances":{"http://localhost:8082":1},"rerank":true}}' \
TOOL= SEARCH_URL= APP_TOOL_URL= uvicorn app:app --host 127.0.0.1 --port 8000
```

**只有对话服务？** 只列这一个模型。这是能跑通请求的最小配置：

```bash
MODEL='{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}}}' \
TOOL= SEARCH_URL= APP_TOOL_URL= uvicorn app:app --host 127.0.0.1 --port 8000
```

检索默认开启（`EMBEDDING=5`），每轮都会尝试。没有服务能提供它时，回答仍会照常返回，只是不带检索上下文，并在响应里说明原因：没列嵌入模型时为 `"retrieval": {"degraded": true, "error": "NotConfigured"}`；列了但连不上则为 `{"degraded": true, "error": "ConnectError"}`。两者都不是 `500`。完全不想尝试检索的话，用 `EMBEDDING=0` 启动。

服务启动后监听 `http://localhost:8000`，可以直接接收 OpenAI 风格的请求：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-user-id: alice' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello"}]}'
```

调用方由 `x-user-id` 请求头标识，它同时决定会话历史的归属、配额和调度优先级。**务必设置它。** 不带这个头时，所有调用方都是同一个匿名用户（`""`）：一个客户端的提示词可能把另一个客户端上一轮的话重新送进模型，两者的账单也记在同一个桶里——这是隐私隐患，不只是默认值问题。`lmlayer` 自己无法区分你的用户；只应转发你已经认证过的身份。

会话历史按用户**和** `session` 归档，并且默认就会跨请求延续：请求体不带 `session` 时，一个用户从始至终只有一段连续对话。为每段对话带上各自的 `session` 才能分开，用 `sessionFork` 可以从中分叉出一个新 id（`sessionFork` 复制历史，源会话不受影响）。历史每轮都会重放，所以在开启新会话之前会一直变长。

`GET /v1/usage` 返回同一用户的余额与当前调度成本；被拒绝的请求返回 402，错误码为 `insufficient_quota`。

错误统一用一个信封 `{"error": {"message", "type", "code"}}`，OpenAI 客户端可以直接解析：

| 情况 | 状态码 | `code` |
| --- | --- | --- |
| 配额用尽 | `402` | `insufficient_quota` |
| 未知模型 | `404` | `model_not_found` |
| 内容不安全 | `422` | `content_filter` |
| 写入向量维度与 `EMBEDDING_DIM` 不符 | `422` | `proxy_error` |
| 种子数据的存储写入失败 | `502` | `storage_unavailable` |
| 上游不可用，或开始输出前发现响应不符合协议 | `502` | `upstream_unavailable` |

聊天上游连不上是新部署最常见的第一个错误（`MODEL` 里的地址写错）。它现在返回 `502` 和这个信封，而不是裸的 `500 text/plain`——后者任何 OpenAI 客户端都无法当作错误解析。

代理开始回复前，如果模型地址连不上、上游返回 HTTP 错误，或者返回 `200` 健康页这类非协议响应，客户端会收到 `502 upstream_unavailable`，正文不含内部上游地址。已开始的流若中途断开，可能没有完成标记，客户端应将其视为未完成。断开的主机、上游报错、配置错误和恢复复验见 `tests/e2e.py` 的 S0d、S0e。

**有一种失败轮次仍然会计费。** 检索发生在聊天调用之前，它的嵌入（和重排）成本在那一刻就已扣除。如果随后的聊天调用失败，这轮返回错误，但余额已经少了检索那部分成本——不会退回。所以对账时应该用**已答复**轮次的成本之和，加上失败轮次的检索成本；全部成功的部署里两者完全相等，`tests/e2e_mw.py` 验的就是这种情形。

### 回复失败与断线

上游在回复开始前失败时，客户端收到 `502 upstream_unavailable`。流式回复中途失败时，
错误通过事件流返回，成功结束标志 `[DONE]` 不会出现。客户端断开后代理释放上游连接和模型槽位，
下一轮可继续。未完成的回答不会作为完成回复计费或保存到会话。

### 检索与余额的入口

**检索**没有独立端点，它是聊天轮次的一部分。用 `POST /v1/embeddings` 加一个 `document` 名称写入数据——这个名称就是之后回来的来源标识：

```bash
curl http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' -H 'x-user-id: alice' \
  -d '{"model":"qwenEmb","input":"保修期是 24 个月。","document":"manual","chunk":10000}'
```

返回 `200` 就表示片段已经落库：写入在回复之前提交，所以紧接着的下一轮聊天就能检索到它，在 PostgreSQL 上和内存后端都一样。写入失败时返回 `502`、错误码 `storage_unavailable`，响应里不带数据库信息，并且这次写入**不计费**——所以响应可以对账：`200` 表示已存且已扣，`502` 表示两者都没有。（上游那次嵌入调用确实发生了，这部分成本由运营方承担。）响应里的 `stored` 是本次写入的行数。

**`EMBEDDING_DIM` 必须等于你的嵌入服务实际输出的向量维度**（默认 1024）。维度不符的写入会被 `422` 拒绝且不计费——以前它返回 `200`、照常扣费、什么都不存，之后每次检索都静默为空。

**语料不按用户隔离。** 存进去的片段属于嵌入模型，不属于调用者：用 `qwenEmb` 写入的内容，任何用该模型的请求都能检索到，跟它的 `x-user-id` 无关。这正是种子数据的用途（运维统一导入一次文档），也意味着 `x-user-id` 不是语料的安全边界。需要互不可见的受众，就各自跑一份 `lmlayer`（或用不同的嵌入模型名）——`document` 只是来源标识，不是访问控制。

只要 `EMBEDDING` 非零（默认 5），聊天轮次就会检索它。从响应体读结果：`sources` 给出实际用到的片段 `{document, text, score}`，`retrieval` 给出候选数量、是否跑了重排，以及被跳过时的 `{"degraded": true, "error": ...}`。流式轮次里这两个字段出现在带 `finish_reason` 的那个 chunk 上。请求体里写 `EMBEDDING=0` 可跳过该轮检索。

同一段文字重复写入会重复存储，也可能被返回两次。目前没有删除或替换端点，所以每个文档只写一次；要重建语料就用一个新数据库。

**余额**只有 `GET /v1/usage` 一个权威来源（带同一个 `x-user-id`）：`quota` 是存储的余额（无上限时为 `null`），每个计费轮次都会改变它，对账以它为准。它的 `cost` 字段范围要窄得多：那是衰减后的调度优先级，多 worker 时**按进程**计算——一次读可能落在还没看到其他 worker 轮次的进程上，所以 `cost` 只当调度参考，不要当账目。共享的那个数字是 `quota`。

### 默认单进程保证什么，扩容后变什么

默认部署是**单进程、无数据库**（内存后端）。这个形态下三件事都真实且被测试过：公平排序（每模型一把优先锁，优先级 = 衰减后的用户成本，同优先级按到达顺序）、有限预算用户的单轮在途闸、每笔完成的扣账只生效一次。

换成**多工作进程共用一个 PostgreSQL** 后，只有最后一条还能在整个部署范围内成立：

| | 单进程 | N 个 worker，同一个 PostgreSQL |
| --- | --- | --- |
| 一次完成的请求只扣一次 | 是 | **是**——扣账是数据库里的一条 `UPDATE`（`debitQuota`） |
| 有限预算用户只有一个在途轮次 | 是 | 否——闸按进程，最多 N 个轮次越过边界 |
| 公平排序与队列容量按整个部署 | — | 否——优先锁和 `instances` 都按进程 |
| `/v1/usage` 的 `cost` 反映所有 worker 的流量 | — | 否——按进程；共享的是 `quota` |

所以要计量配额，单 worker 就能得到上面描述的边界。多个 worker 仍会收齐每一笔扣账，但有两个上限会相乘。

**队列容量按 worker 计算，算法是乘法。** 每个 worker 读到同一份 `MODEL`，各自按配置的实例数建一把自己的锁，所以某个模型在整个部署里能同时进行的调用数是

> `sum(instances) × worker 数`

`instances: {"http://a":2}` 配 4 个 worker，实际是 **8** 个并发调用，不是 2 个。没有能在部署层面把它压小的开关：`instances` 只存在于每个 worker 内部。要定这个数，就用你想要的总量除以 worker 数——想要 8 个槽位就用 `instances: {"http://a":2}` 配 4 个 worker，或者 `{"http://a":1}` 配 4 个 worker、接受总量 4——并注意每个地址只能拿到整数个槽位，所以按地址算出来的总量永远是 worker 数的整数倍。最小繁忙实例选择同样在每个 worker 内部计算，因此配置多个实例时，同一个上游仍可能收到「每 worker 每槽位一个」的调用。

**有限预算用户的在途轮次也按 worker 计算。** 单轮闸是进程内的锁，N 个 worker 可以各自为同一用户保留一个在途轮次：有限预算最多会被每 worker 一个轮次越过，而每次越界轮次的成本只有拿到回复后才知道。只有单 worker 时，这个闸才是整个部署范围的边界。

内存后端无法服务多个 worker，因为它所有状态都在进程内。

### 使用持久化存储

启动带 pgvector 的 PostgreSQL，并把 DSN 传给 `lmlayer`：

```bash
docker run --network host -d --name lmlayer-db \
  -e POSTGRES_USER=root \
  -e POSTGRES_PASSWORD=root \
  -e POSTGRES_DB=postgres \
  pgvector/pgvector:pg18

DB=postgresql+asyncpg://root:root@127.0.0.1:5432/postgres \
uvicorn app:app --host 0.0.0.0 --port 8000
```

首次启动时 `lmlayer` 会创建 `vector` 扩展、建表并建 HNSW 索引，之后再次启动是幂等的。`EMBEDDING_DIM` 同时决定向量列宽和表名（默认 `embedding1024`，检查里用 `embedding64`），一旦有数据就不要改。

没有 Docker 也能自己验证持久化——只要软件源里有 PostgreSQL 18 和 pgvector：

这套流程使用**由脚本新建的专用临时实例**，也是运行持久化检查的唯一推荐方式。它不是「把检查指向你已有实例」的做法。

```bash
PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh start   # 新建并启动一个实例
PGTMP=/tmp/lmlayer-pg-check eval "$(PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh env)"
.venv/bin/python tests/e2e_pg.py   # 重启代理后同一会话与检索来源仍然可用
PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh stop    # 停止，数据保留
PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh destroy # 删除这个实例
```

`PGTMP` 默认是 `/tmp/lmlayer-pg`，所以如果你在 shell 里统一设置一次，上面的前缀可以省略；这里写出来是因为每个子命令都必须用同一个值。流量只走回环地址，脚本只用 `apt-get download` 和 `dpkg -x`（不安装、不起服务、不要密码）。

**目录命令会碰什么。** 只碰脚本自己创建的目录，这条规则适用于三个子命令。`start` 负责创建 `$PGTMP` 并写入标记；`start`、`stop`、`destroy` 都拒绝不存在或没有该标记的 `$PGTMP`，因此都不会接管、停止或删除你自建的目录。数据目录由 `$PGTMP` 推导、不接受外部输入，所以 `stop` 无法被指向别的实例的数据目录。`destroy` 只在对停机有确认之后才删：如果 `pg_ctl` 失败，或之后服务仍有响应，它会报错退出并保留目录，而不是在运行中的服务下面删文件。要使用你已经在跑的 PostgreSQL，走下面的 `LMLAYER_PG_BASE` 路径，而不是这个脚本。

**检查会碰什么。** 每次运行都会在 `LMLAYER_PG_BASE` 指向的实例上新建一个自己的库（`lmlayer_e2e_<随机后缀>`），让代理连它，并在 `finally` 里只删这一个库。失败的一轮会收尾，被中断的一轮也会：`SIGTERM`、`SIGINT`、`SIGHUP` 会被转成异常，从而走同一套清理。完全来不及清理的情况（`SIGKILL`、断电）会留下一个名为 `lmlayer_e2e_*` 的库，且故意保留：后续运行无法区分「废弃的库」和「并行复验正在用的库」，因此绝不回收不是自己创建的库。需要的话请自行删除；`./tests/pg_temp.sh destroy` 本来就会删掉整个临时实例。检查里没有 `DROP TABLE`：空库来自「新建」，运行前已存在的库不会被读、写或清理。它不接受你传入的 `DB`——`env` 故意不导出 `DB`；DSN 用 `urlsplit` 重写，因此 `?ssl=require` 这类参数会保留，并且仍然指向新库。

正因为这种隔离，它可以安全地跑在你为测试而控制的共享 PostgreSQL 上。但这不等于「可以指向生产库」：一轮运行仍会在那台实例上建库、删库，`WITH (FORCE)` 还会断开恰好连着同名库的其它会话。检查请用临时实例。

要在已有实例上跑检查，自己设置 `LMLAYER_PG_BASE` 并跳过这个脚本；检查仍然只建、只删自己的库，不会碰那台实例上的其它东西。

### Docker Compose

```bash
cp .env.example .env
# 编辑 .env：DB 和 MODEL 里的地址必须能从容器内部访问。
docker compose up --build
```

`.env.example` 是按“在宿主机直接运行”写的（地址为 `127.0.0.1`）。用 Compose 时，把数据库主机改成 `db`，上游地址改成容器能访问到的地址。

## 现在能做什么

- **OpenAI 兼容端点**——`/v1/chat/completions`、`/v1/embeddings`、`/v1/rerank`，其余路径原样透传。
- **安全校验**——对用户输入、模型输出和每个流式分块做正则检查，可选接入安全模型。工具参数和工具输出目前不做校验。
- **服务端会话**——按用户和会话保存历史，支持会话分叉，并记录缓存、Prompt、生成等指标。
- **自动 RAG**——先嵌入查询，从 pgvector 或本地 NumPy 存储中召回候选，再重排并注入 Prompt。
- **联网搜索工具**——设置 `SEARCH_URL` 后模型可以搜索；本轮响应会列出它用到的页面及链接，搜索失败时则报告为降级。见下文“联网搜索”。
- **工具循环**——Python 和 Bash 工具以子进程方式执行，硬超时 60 秒。默认的 `python`/`bash` 跑在 `docker run --rm ipython/ipython` 容器里；命名恰好相反的 `docker/python`/`docker/bash` 则直接跑在服务自身所在的环境里，没有任何隔离。
- **配额与成本记账**——按用户累计成本（指数衰减）作为调度优先级，并在任何开销发生**之前**检查配额，所以余额耗尽的用户不会产生任何成本：不发嵌入、不重排、不请求上游，直接返回 `402 insufficient_quota`。配额有限的用户同一时刻只有一轮请求在途，因此无论调用方是一轮一轮发还是二十轮同时发，边界都一致。`DEFAULT_QUOTA` 默认不设置，即不限额度、也不启用这道闸；设成数字才开始计量。成本要等响应计量后才确定，所以在途的那一轮仍可能按自身成本越过余额——它是消费刹车，不是硬上限。边界见 [`docs/project-status.md`](docs/project-status.md)。
- **公平调度**——每个模型一把优先锁（优先级即该用户衰减后的成本），并按实例空闲程度选择上游。

> **多工作进程下，一次完成的请求只计一次账。** 扣账是 PostgreSQL 里的一条语句（`debitQuota`，`db/pg.py`）：`UPDATE ... SET quota = quota - :cost`，所以多个工作进程不会互相覆盖对方的扣账；`tests/e2e_mw.py` 会核对余额的变动正好等于已答复轮次报出的成本之和。仍有两件事是**按进程**的，扩容前要知道。**队列容量**按进程计算并且是乘法：某个模型在整个部署里的并发上行调用数是 `sum(instances) × worker 数`，所以 `instances: 1` 配 4 个 worker 就是 4 个并发调用；没有部署级的设置项，要用你想要的总量除以 worker 数。**有限预算用户的「单轮在途」闸**也按进程，因此预算可能被超出一个以上的在途轮次（每个 worker 一轮），直到闸门挪到共享存储里为止。任何 worker 数量下 +1 轮都无法避免，因为成本要在回复之后才知道——配额是花销刹车，不是硬上限。未配置 `DEFAULT_QUOTA` 的部署既没有闸也没有预算，以上两条都不适用。
- **流式输出**——SSE 流式返回，边生成边检查。
- **存储可切换**——生产用 PostgreSQL/pgvector，开发用内存后端。

## 架构

```
OpenAI 客户端
     │  /v1/chat/completions · /v1/embeddings · /v1/rerank · /*
     ▼
┌──────────────────────────── lmlayer ────────────────────────────┐
│  安全校验  →  RAG（嵌入 → 召回 → 重排）  →  配额 + 优先锁        │
│     →  请求上游  →  流式返回 / 工具循环  →  响应                 │
└───────────────┬───────────────────────────────┬─────────────────┘
                │                               │
      PostgreSQL + pgvector              OpenAI 兼容上游
      （或内存 NumPy）                   （llama.cpp、vLLM、SGLang……）
```

| 路径 | 职责 |
| --- | --- |
| `app.py` | FastAPI 路由、流式响应、透明透传 |
| `core.py` | 对话/嵌入/重排流水线、安全校验、RAG、成本与调度 |
| `tool.py` | 工具定义与子进程执行 |
| `util.py` | 优先锁和文本切块 |
| `db/` | PostgreSQL 与内存后端，共用一个接口 |
| `tests/smoke_import.py` | 导入应用并断言 OpenAI 兼容表面存在 |
| `tests/e2e.py`、`tests/fake_upstream.py` | 基于回环地址与确定性假上游的端到端检查 |

### 联网搜索

检索只能回答你已经写入的语料；它无法回答一个在你写入之后才发布的页面。要覆盖这种情况，把 `SEARCH_URL` 指向一个搜索后端，模型就会拿到一个可以自行调用的 `search` 工具：

```bash
SEARCH_URL=http://127.0.0.1:8088 SEARCH_KIND=searxng python -m uvicorn app:app
```

后端有两种，由 `SEARCH_KIND` 选择：

**`SEARCH_KIND=searxng`**——自建 [SearXNG](https://docs.searxng.org/)。这是从一份检出到真实结果最短的路：不需要你写适配器。SearXNG 默认不输出 JSON，所以要在 `settings.yml` 里打开，并固定你信任的引擎：

```yaml
use_default_settings:
  engines:
    keep_only: [wikipedia]
general:
  contact_url: https://search.example.org/contact
search:
  formats: [html, json]
  default_lang: en-US
engines:
  - name: wikipedia
    display_type: [list]
server:
  bind_address: 127.0.0.1
  port: 8088
  limiter: false
```

请把示例联系方式替换成可以联系到你的网页。SearXNG 的 Wikipedia 引擎需要此项。
另外在实例配置中设置自己的服务密钥。

然后用一条命令验证你自己的后端：

```bash
SEARCH_URL=http://127.0.0.1:8088 SEARCH_KIND=searxng \
  python tests/search_smoke.py --upstream http://127.0.0.1:8080 --query "Who was Ada Lovelace?"
```

`tests/search_smoke.py` 会对**你的**后端走一遍普通聊天入口；只有真的拿到一个页面并归属给了调用方，它才返回 0，所以可以直接当部署门禁。它不是模型质量测试：只看来源，不评判回答文字。

**`SEARCH_KIND=generic`**（默认）——其他任何后端，一个 POST：

```
POST <SEARCH_URL>  {"query": "...", "top": 3}
 -> {"results": [{"url": "...", "title": "...", "snippet": "..."}]}
```

模型调用该工具后，本轮响应给调用方两样可用的东西。`sources` 列出回答所依据的全部材料，每项都带 `origin`：你写入的段落是 `"seeded"`（`document` 是你给的名字），本轮抓取的网页是 `"search"`（`document` 就是 URL，另有 `title` 与 `text`）。一轮对话可能两者都需要——你的内部策略加上写入之后才发布的发布说明——这时两者都在，并各自标注，你能分清哪个是哪个。`search` 表明这一轮是否真的从后端取到了结果（`sourced`），或者因为后端失败而降级（`degraded`）；降级时本轮照常回答，只报告失败而不报错。

流式的一轮只在**一个**带 `finish_reason: "stop"` 的分块上携带这些信息——也就是客户端会停下来的那个事件。它不会被挂到轮次中间的工具调用上，所以读到第一个 `stop` 就停的客户端也拿得到全部来源。

不设置 `SEARCH_URL` 时，工具根本不会提供给模型，未配置的部署不会把一轮花在必然失败的搜索上。`tests/e2e.py` 用本地合成后端（`tests/fake_search.py`）跑通这条路径，覆盖 `generic` 与 `searxng` 两种契约，以及检索与联网混合的一轮；不产生任何外部流量。

## 配置

所有配置都走环境变量，完整带注释的列表见 [`.env.example`](.env.example)。最常改的几个：

| 变量 | 作用 |
| --- | --- |
| `DB` | 异步 PostgreSQL DSN；不设置则使用内存后端 |
| `MODEL` | 模型名到上游实例、成本、角色的 JSON 映射 |
| `EMBEDDING_DIM` | pgvector 维度，默认 `1024` |
| `EMBEDDING`、`RERANK` | 召回候选数与重排后保留数 |
| `DEFAULT_QUOTA` | 首次出现的用户获得的额度，单位与模型成本相同（默认 `inf`，即不限） |
| `TIME_FAC` | 用户调度成本每秒保留的比例（默认等价于 3600 秒半衰期） |
| `SAFE_RE`、`SAFE_MODEL` | 安全正则与可选的安全模型端点 |
| `LOG_BODY` | 默认 `markers` 记录请求结构和响应大小，`full` 另记录全文，`off` 关闭逐轮正文和摘要日志 |
| `TOOL` | 暴露给模型的工具，默认 `python bash` |
| `SEARCH_URL` | 搜索后端地址；不设置则完全不向模型提供 `search` 工具 |
| `SEARCH_KIND` | `searxng` 表示自建 SearXNG，`generic` 表示单 POST 契约（默认 `generic`） |
| `SEARCH_TOP` | 每次搜索返回给模型的结果数，默认 `3` |
| `PROMPT`、`PROMPT_RAG` | 系统提示词与 RAG 提示词模板 |

会话保存在配置的存储后端。默认服务日志记录上游地址、消息数量和角色等诊断信息，
提示词和回答正文留在会话存储中。需要在本地逐字调试时可显式开启 `LOG_BODY=full`。

## 开发

安装本项目依赖后，运行 `python tests/client_release.py`。它用本地合成上游复验
回复、断线、检索对账和默认日志。

运行冒烟检查。它会导入应用并确认四个具名路由存在，不会启动数据库，也不会连接模型服务：

```bash
python tests/smoke_import.py
```

运行端到端检查。它会在回环地址上启动一个确定性的假上游和真实代理，用官方 `openai` 客户端驱动，并断言上文描述的可见行为：

```bash
pip install openai
python tests/e2e.py            # 加 --verbose 会输出代理日志
```

它不需要数据库、真实模型或凭据，所有流量都不离开 `127.0.0.1`。覆盖：一次普通对话、显式用户与会话（含会话分叉）、检索来源、联网搜索（针对本地合成后端 `tests/fake_search.py`）、流式输出、并发下的公平排队，以及串行与并发两种情形下的配额边界。它跑在内存后端上，因此不能说明 `db/pg.py` 的任何事情。

`tests/e2e_pg.py` 覆盖 PostgreSQL 后端：在实例上新建一个一次性数据库，让代理连它，先启动、停掉、再启动，断言同一显式会话和同一批检索来源仍然回来，最后只删这个库。它碰不到任何已有的库或表。它需要一个真实实例——见上文「使用持久化存储」里的一行命令。通过只是一项证据，不是保证：[`docs/project-status.md`](docs/project-status.md) 里列的边界依然成立。

`tests/e2e_mw.py` 检查多工作进程共用同一个数据库时最要紧的那条承诺：**一次完成的请求只计一次账**。它用 `gunicorn` + `UvicornWorker` 跑起应用、共用一个 PostgreSQL，用某账户的第一笔普通请求开户，再让若干普通轮次分散到各个 worker 上，最后把这些轮次自己报出的成本之和与 `GET /v1/usage` 显示的余额变动对比；同一账户首批并发请求也用同样口径核对。`MW_WORKERS=1` 用完全相同的检查做对照。它和 `tests/e2e_pg.py` 一样需要真实的集群，只创建并删除自己的 `lmlayer_e2e_mw_*` 数据库。

项目是纯 Python，没有构建步骤。`docker-compose.yml` 提供本地 pgvector + 服务的组合，[`docs/project-status.md`](docs/project-status.md) 记录了当前实现状态和已知边界。

## 参与贡献

欢迎提 Issue 和 Pull Request。改动尽量聚焦，提交 PR 前跑一遍冒烟检查（改到流水线的话再跑 `python tests/e2e.py`）；行为或配置发生变化时，请同步更新文档。简短说明见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 路线图

**已实现**

- [x] OpenAI 兼容的对话、嵌入、重排端点与透传，以及 `GET /v1/usage`
- [x] 用户输入、模型输出和流式内容的安全校验
- [x] 服务端会话历史与会话分叉
- [x] 基于 pgvector 或内存 NumPy 的自动 RAG
- [x] Docker/宿主工具执行与硬超时
- [x] 按用户计费、配额限制与成本衰减
- [x] 基于优先级的公平调度与最空闲上游选择
- [x] 带增量安全检查的 SSE 流式输出

**计划中**

- [x] 联网搜索工具（`SEARCH_URL`，见“联网搜索”。自建 SearXNG 不需要适配器；其他后端需要在 `generic` 契约后面放一个适配器。后端本身不随项目提供。）
- [ ] 安全流水线的端到端测试（检索已有 `tests/e2e.py` 覆盖）
- [x] 在端到端检查里覆盖 PostgreSQL/pgvector 后端（`tests/e2e_pg.py`，需要真实实例；只覆盖了一组版本）
- [ ] 粘性会话路由——`_STICK` 只有读取，没有任何地方写入
- [ ] 对工具参数与工具输出做安全校验
- [ ] 理清 `python`/`bash` 与 `docker/python`/`docker/bash` 的命名，让隔离模式一眼可辨
- [ ] 为工具隔离补一份加固部署说明

长期目标是让 `lmlayer` 成为应用与任意模型服务之间那层“看不见的运行层”：一个端点就已经具备安全、记忆、检索、工具、预算和公平访问，而模型服务本身始终可以替换。

## 许可证

[AGPL-3.0](LICENSE)。
