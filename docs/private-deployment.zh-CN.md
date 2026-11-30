# 部署一个私有应用

这套配置适用于已经有登录的应用：单个 lmlayer worker、专用 PostgreSQL/pgvector、一个模型，可选应用回调。模板关闭内置命令执行、网页搜索和检索。**只有你的认证网关应当面向客户端**：lmlayer 信任 `x-user-id`，不检查登录，也不判断用户是否有权查看订单等应用数据。

## 宿主机启动（POSIX，已实跑）

在仓库根目录，用 Python 3.12 安装依赖、复制配置模板：

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
(umask 077; cp -n .env.private.example .env.private)
chmod 600 .env.private
```

在已安装 PostgreSQL 18 和 pgvector 的新实例上，由数据库管理员进入 `psql` 执行一次：

```sql
CREATE ROLE lmlayer LOGIN;
\password lmlayer
CREATE DATABASE lmlayer OWNER lmlayer;
\connect lmlayer
CREATE EXTENSION vector;
```

为 `lmlayer` 生成密码，数据库只监听回环或仅对受信服务开放。数据库管理员负责安装扩展；应用角色不是集群超级用户，但须能在专用数据库里建表和索引。编辑 `.env.private`：

```dotenv
DB='postgresql+asyncpg://lmlayer:YOUR_PASSWORD@127.0.0.1:5432/lmlayer'
MODEL='{"orders":{"cost":1,"instances":{"http://127.0.0.1:8080":1}}}'
DEFAULT_QUOTA=100
EMBEDDING=0
TOOL=
SEARCH_URL=
```

模型 URL 填基础地址，不带 `/v1/chat/completions`。使用私有模型服务；若上游另需凭据，由受信的模型代理独立加上。lmlayer 不转发用户登录凭据，`APP_TOOL_TOKEN` 只给回调。纯文本配置不要在 `MODEL` 中添加向量或重排模型；`EMBEDDING=0` 只是默认值，不会强制关闭已配置的检索。DSN 中密码若含 URL 保留字符，要先做百分号编码。用 `--env-file` 启动时，文件中的值覆盖同名环境变量。启动缺少数据库配置时会直接报错，不会悄悄改用内存。

不开回调，保持 `APP_TOOL_URL`、`APP_TOOL_TOKEN` 空白。需要回调时，填写固定的回调 URL（含路径）和独立令牌；回调验证 `Authorization: Bearer …`，校验 `name`、`arguments`，并按 `x-lmlayer-user` 授权，不能用参数中的用户 ID 替代。

用专用服务账户运行网关和 lmlayer（两者同 UID）。目录要在识别 POSIX 权限和 Unix socket 的本地文件系统上，例如 WSL 的 Linux 家目录，不要选 `/mnt/c` 或 `/mnt/d`。

```sh
runtime_dir="$HOME/.local/run/lmlayer-private"
install -d -m 700 "$runtime_dir"
python -m private_deploy --env-file .env.private --socket-dir "$runtime_dir"
```

出现 `Application startup complete` 后，网关连接 `$runtime_dir/lmlayer.sock`（`0600`），无需开放 TCP。网关应当：

- 先验证登录并取稳定的账号 ID，只转发 `POST /v1/chat/completions` 和 `GET /v1/usage`；客户端不能走文档写入或其他转发路由。
- 用已验证的账号构造新 `x-user-id`，不转发客户端自报身份、Cookie 或登录令牌。对 socket 可用 `httpx.AsyncHTTPTransport(uds=socket_path)`，配 `base_url="http://lmlayer"`。
- 把响应状态、Content-Type 和 SSE 数据逐段转发，不等整个响应结束；面向网络的入口用 TLS。[网关复跑样例](../tests/application_gateway.py)只演示转发，不是生产登录实现。

已有登录的 OpenAI SDK 客户端把 `base_url` 指向**网关**的 `/v1`，把 `api_key` 设为网关签发的会话令牌，可参考[完整 SDK 调用](private-deployment.md#2-start-lmlayer-and-connect-the-authenticated-gateway)。给每个会话设置一个 `session`，用同一登录读 `/v1/usage`；用相同 `session`、`messages=[]`、不带工具且不开流式来免费查看历史。重启前让进行中的请求完成，停止 lmlayer，再用同一命令、DSN 和 socket 目录启动。网关地址不变，已完成历史和余额应保持一致。

## Compose（尚未容器实跑）

沿用 `.env.private`，另用 `openssl rand -hex 24` 生成并填写 `PRIVATE_DB_PASSWORD`；Compose 自动构造内置数据库的 `DB`，不要手填。`MODEL`、`APP_TOOL_URL` 填容器内可达的名称（例如 `http://model:8080`、`http://gateway:8081/lookup`），不要用容器自己的 `127.0.0.1`。启动前确认 shell 没有同名变量覆盖配置文件。

把自己的网关、模型和回调服务接入受信 `application` 网络。网关连接 `http://lmlayer:8000`，也只有网关对客户端开放。**仓库配置不发布 lmlayer 或 PostgreSQL 端口**；数据库另在私有网络。不要让不受信任的服务接入能直连 lmlayer 的网络。内置数据库是独立集群，应用使用其引导超级用户；需要独立低权限角色时请用上面的宿主步骤，或单独管理数据库。

```sh
docker compose --env-file .env.private config --quiet
docker compose --env-file .env.private up --build -d
docker compose --env-file .env.private logs lmlayer
```

用 `docker compose --env-file .env.private ps` 确认两个后端没有发布端口，并从自己的网关做流式测试。停启用 `down` 再 `up -d`，不要加 `-v`。新的 `private-pg18` 卷不会自动迁移旧示例的 `pgdata`；如有旧数据，先备份再明确迁移。只改配置中的密码不会旋转已初始化数据库的密码。镜像、健康检查、卷回读、网络隔离和入口 SSE 仍需在有容器引擎的环境核实。

## 离线复跑

预装仓库依赖、`openai`、PostgreSQL 与 pgvector；用非 root 账号运行。脚本只启动自己的临时回环数据库，使用仓库的配置模板和私有部署命令，不访问外部服务。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u tests/private_deployment.py \
  --pg-bin /usr/lib/postgresql/18/bin
```

若仓库在不能创建 Unix socket 或不能设置 `0700` 的文件系统，追加 `--runtime-dir /tmp`。当轮 PGDATA 和 socket 目录结束后清理。见[双账户、SSE 与重启验收结果](evidence/private-deployment.md)。
