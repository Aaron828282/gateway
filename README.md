# Video Pipeline Gateway

`正式版_gateway` 已整理为一个可独立托管到 GitHub、并可在云端单机部署的网关服务项目。

它负责：

1. 校验团队级访问凭证与配额。
2. 从 Langfuse 拉取提示词与对应配置。
3. 持有服务端模型 API Key，并代表业务后端调用模型平台。
4. 对外暴露统一的媒体生成与分析接口。

## 当前部署定位

这套项目现在适合：

1. 单机部署到一台云服务器。
2. 由你的网站后端以服务到服务的方式调用。
3. 使用 SQLite 作为轻量持久化存储。

这套项目暂不适合：

1. 多实例水平扩容。
2. 高并发写入场景。
3. 把数据库和凭证管理交给 SQLite 长期承载的大规模生产环境。

如果未来要做多实例或更稳妥的生产化部署，建议把 `data/gateway.db` 迁移到 PostgreSQL。

## 项目结构

```text
.
├─ src/video_gateway/          # 核心服务代码
├─ scripts/                    # Windows / Linux 启动与管理脚本
├─ data/                       # SQLite 数据目录（需做持久化）
├─ Dockerfile                  # 容器镜像构建
├─ docker-compose.prod.yml     # 单机生产部署编排
├─ .env.example                # 本地开发模板
└─ .env.production.example     # 云端部署模板
```

## 环境变量

第一次使用时先复制模板：

```bash
cp .env.example .env
```

云端部署建议：

```bash
cp .env.production.example .env
```

重点配置项：

1. `LANGFUSE_PUBLIC_KEY`
2. `LANGFUSE_SECRET_KEY`
3. `LANGFUSE_BASE_URL`
4. `ANALYSIS_API_KEY`
5. `FRAME_VISION_API_KEY`
6. `IMAGE_FEATURE_API_KEY`
7. `REWRITE_API_KEY`
8. `FIRST_FRAME_API_KEY`
9. `VIDEO_GENERATE_API_KEY`

说明：

1. `GATEWAY_DATABASE_PATH` 本地开发可用 `./data/gateway.db`。
2. 容器部署建议使用 `/app/data/gateway.db`。
3. `LANGFUSE_PROMPT_CACHE_TTL_SECONDS=0` 表示每次请求都实时拿最新 prompt 配置。

## 本地开发启动

### Windows

```powershell
Copy-Item .env.example .env
.\scripts\setup_env.ps1
.\scripts\run_server.ps1
```

### Linux / macOS

```bash
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
bash ./scripts/run_server.sh
```

健康检查：

```bash
curl http://127.0.0.1:8787/health
```

## Docker 云端部署

### 1. 准备服务器

确保云服务器已安装：

1. Docker
2. Docker Compose Plugin

### 2. 准备配置

```bash
cp .env.production.example .env
mkdir -p data
```

然后填写真实密钥与 Langfuse 信息。

### 3. 启动服务

```bash
docker compose -f docker-compose.prod.yml up -d --build
```

查看状态：

```bash
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f gateway
```

停止服务：

```bash
docker compose -f docker-compose.prod.yml down
```

## 团队管理命令

### 初始化数据库

```bash
python -m video_gateway.admin_cli init-db
```

### 创建团队

```bash
python -m video_gateway.admin_cli create-team --team-name "Team A"
```

### 设置权限与配额

```bash
python -m video_gateway.admin_cli set-policy \
  --team-id team_xxx \
  --allow-frame-vision true \
  --allow-script-analysis true \
  --allow-rewrite-script true \
  --allow-first-frame-image true \
  --allow-video-generate true \
  --allow-debug false \
  --max-requests-per-day 100 \
  --max-requests-per-minute 10 \
  --max-video-duration-seconds 600 \
  --max-frame-count 64
```

### 查看团队

```bash
python -m video_gateway.admin_cli show-team --team-id team_xxx
```

### 列出全部团队

```bash
python -m video_gateway.admin_cli list-teams
```

### 轮换凭证

```bash
python -m video_gateway.admin_cli rotate-secret --team-id team_xxx
```

## 发给业务后端的最小配置

业务后端只需要知道这些：

```env
GATEWAY_BASE_URL=https://your-gateway.example.com
GATEWAY_TEAM_ID=team_xxx
GATEWAY_CLIENT_ID=client_xxx
GATEWAY_CLIENT_SECRET=secret_xxx
```

不要把下面这些发给业务后端或前端：

1. `LANGFUSE_SECRET_KEY`
2. `ANALYSIS_API_KEY`
3. `FRAME_VISION_API_KEY`
4. `IMAGE_FEATURE_API_KEY`
5. `REWRITE_API_KEY`
6. `FIRST_FRAME_API_KEY`
7. `VIDEO_GENERATE_API_KEY`

## 推荐上线方式

推荐链路：

`Frontend -> Backend -> Gateway -> Langfuse / Model API`

建议：

1. 前端不要直接访问网关。
2. 网关只允许你的网站后端访问。
3. 云服务器至少通过安全组、反向代理或防火墙限制来源 IP。
4. `data/` 目录必须持久化备份。

## 初始化为独立 GitHub 仓库

如果当前目录还不是 Git 仓库，可执行：

```bash
git init -b main
git add .
git commit -m "feat: initialize video pipeline gateway"
git remote add origin <your-github-repo-url>
git push -u origin main
```

## 后续建议

如果你准备把它作为长期线上网关使用，下一步建议优先做这三件事：

1. SQLite 迁移 PostgreSQL。
2. 增加反向代理与 HTTPS。
3. 补充自动化健康检查与备份策略。
