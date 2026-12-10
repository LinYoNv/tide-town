# 潮汐小镇 · Tide Town

> **自托管、多角色并发、常驻生活的 AI 伴侣小镇** —— 融合双层交互地图、自主日程漫游、角色隔离长期记忆、衣橱穿搭与多参考图生图、语音合成、主动推送以及 Android 16 伴侣 App（含 2 秒 Web OTA 热更新）。

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Capacitor 8](https://img.shields.io/badge/Android%2016-Capacitor%208%20%28API%2036%29-3DDC84?logo=android&logoColor=white)
![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)

> [!IMPORTANT]
> **免费声明与防倒卖提示**：本项目由作者免费公开分享，唯一官方仓库地址为 [github.com/LinYoNv/tide-town](https://github.com/LinYoNv/tide-town)。**严禁任何形式的商业售卖、付费打包/代部署、闲鱼/淘宝等平台倒卖以及商业化收费托管**。如果你是通过付费购买获得本项目，请立即申请退款！

---

## 核心特性

### 1. 双层交互小镇地图与建筑户型
- **小镇总览 + 建筑室内多楼层**：外层为手绘水彩俯视小镇地图（支持清晨 / 午后 / 黄昏 / 深夜四时段天色氛围光影），点进建筑即可切换多楼层室内户型与房间视图。
- **可视化步行漫游**：角色跨地点或跨房间移动时沿路网逐跳步行，支持配置单跳耗时（`RP_TOWN_WALK_SECONDS_PER_HOP`），实时通过 WebSocket 同步至前端。
- **自定义底图与坐标微调**：网页端支持直接上传自定义总览底图与房间背景图，并可拖拽微调各建筑地点坐标；配套手绘提示词手册见 [`docs/NAI_MAP_PROMPTS.md`](docs/NAI_MAP_PROMPTS.md)。

### 2. 多角色并发自主生活引擎
- **自主日程与分钟级同步**：后台调度器（`BackgroundLifeScheduler`）按真实系统时区为每位角色规划日常日程，并按分钟级心跳推进位置、状态、穿搭与作息切换。
- **实时心声气泡与后台小剧场**：角色在小镇活动时会产生可感知的心声气泡；同处一室的角色在用户不在场时也会触发自然互动小剧场（`BackstageService`）。
- **每日回忆录与日记**：自动沉淀角色视角的每日生活摘要与重要互动记忆。

### 3. 全场景自然对话与睡眠隔离
- **私聊、多人同房群聊与手机异地聊天**：当多名角色位于同一房间时，内置并发发言仲裁器（`AirCoordinator`）协调轮次与自然接力，避免机械复读或抢话；异地时可通过「手机」频道收发消息。
- **频道睡眠隔离与睡醒自动回复**：角色处于休息/睡眠时段（`RestGate`）时不会出戏秒回，当面打扰与手机留言实行频道隔离；角色自然醒来后会自动补回离线手机消息。

### 4. 长期记忆、世界书与 KV-Cache 友好提示词
- **角色隔离长期记忆**：每位角色拥有独立的记忆分类、混合检索（`jieba` 分词 + 向量/语义检索）与自动总结生命周期，确保不串忆、不泄密。
- **兼容 SillyTavern 的世界书引擎**：支持标准 JSON 与酒馆世界书导入导出、关键词触发与位置插入。
- **KV-Cache 友好拼装与实时透视**：提示词采用「静态前缀 + 动态尾注」分离结构以最大化上游 Prompt Cache 命中率；内置 **Prompt Inspector** 与 **Wire Inspector**，可实时查看每次请求的完整拼装结构与原始收发报文。

### 5. 多模型路由与中转容错
- **按用途独立路由**：聊天主模型、日程/后台轻模型、记忆摘要、人设审查、生图与语音可分别绑定不同模型供应方与模型 ID。
- **广泛协议与中转兼容**：原生支持 OpenAI 兼容接口、Gemini 接口及自定义中转/隧道兼容模式（支持英文 CoT 过滤、请求重试与健康探测）。

### 6. 衣橱换装与多参考图生图
- **角色衣橱与日常换装**：支持为角色维护多套服装、在聊天中赠送衣物并自动整理入柜，以及随日程自动换装。
- **多参考图场景生图**：结合角色立绘、当前穿搭与用户形象参考图生成对话场景插图；兼容 NovelAI 原生接口、OpenAI Image（`gpt-image-1` 等）以及自定义中转通道（零硬编码第三方域名，全部可在页面或环境变量中自由配置）。

### 7. TTS 语音合成与双通道主动推送
- **TTS 语音与本地缓存**：支持 Fish Audio 等语音合成服务，音频自动缓存至本地，聊天页可按需播放或自动播报。
- **人设审查驱动的主动联系**：角色在合适时机主动发消息前会经过 Fail-Closed 人设一致性审查（`PersonaJudge`），过滤出戏或未核实的自我动作声明。
- **双通道高可靠送达**：Android 伴侣 App 优先通过独立原生 OkHttp WebSocket（带 ACK 回执）秒级推送；离线或 ACK 超时（默认 20 秒）自动降级至自建私有 `ntfy` 渠道兜底。

### 8. Android 16 伴侣 App 与 2 秒 Web OTA 热更新
- **Capacitor 8 原生壳（API 36）**：直接复用 `frontend/dist` 静态产物，完整支持 Android 16 强制 Edge-to-Edge 安全区适配与 `remoteMessaging` 前台推送保活服务（严格零 `dataSync`）。
- **2 秒 Web OTA 热更新**：前端功能更新无需重新编译或侧载 APK，通过 `publish_web_bundle.sh` 原子发布 ZIP 包后，App 内置 `AppUpdater` 插件自动校验 SHA-256 与最低原生版本并原子切换，启动异常自动回滚防变砖。

---

## 技术栈与项目结构

### 技术栈

| 层级 | 核心技术 |
|---|---|
| **后端** | Python 3.12+ · FastAPI · Uvicorn（单 worker） · SQLite (WAL + `aiosqlite`) · `httpx[socks]` · `jieba` · `numpy` · `cryptography` · `Pillow` |
| **前端** | React 19 · TypeScript 5.8 · Vite 6 · Tailwind CSS 4 · Zustand · React Router 7 · Lucide Icons |
| **移动端** | Capacitor 8 · Android 16 (`compileSdk=36` / `targetSdk=36`) · Kotlin · OkHttp · Gradle 8.14 |
| **运维部署** | Ubuntu · systemd · Caddy（`flush_interval -1`） · 自托管私有 `ntfy` · SQLite 在线备份脚本 |

### 目录结构

```text
tide-town/
├── .env.example                 # 后端与部署脚本环境变量模板
├── .gitignore                   # 敏感数据、凭据、构建产物与签名密钥忽略规则
├── LICENSE                      # PolyForm Noncommercial 1.0.0 非商用许可协议
├── README.md                    # 项目总览与使用指南（本文件）
├── backend/                     # FastAPI 后端服务
│   ├── pyproject.toml           # Python 依赖与 pytest 配置（uv 管理）
│   ├── assets/map-defaults/     # 内置通用无人手绘地图与房间默认底图
│   ├── app/
│   │   ├── config.py            # 环境变量与数据目录配置（默认 ./data）
│   │   ├── main.py              # FastAPI 应用入口、中间件、调度器与 SPA 托管
│   │   ├── api/                 # REST & WebSocket 路由（auth/chat/map/schedule/memory/wardrobe/image_gen/tts/proactive/app_release 等）
│   │   ├── auth/                # 单人密码认证、滑窗防爆破限流、会话管理
│   │   ├── chat/                # 多人同房发言仲裁 (AirCoordinator)、时间线与回合编排
│   │   ├── db/                  # SQLite WAL 封装、迁移脚本与密钥加密存储
│   │   ├── image_gen/           # NAI / OpenAI Image / 自定义中转多参考图生图服务
│   │   ├── llm/                 # 统一 LLM 客户端、中转兼容层与 Wire Inspector
│   │   ├── memory/              # 角色隔离长期记忆分类、检索、总结与生命周期
│   │   ├── proactive/           # 主动发言引擎、Fail-Closed 人设审查与推送分发器
│   │   ├── prompt/              # KV-Cache 友好静态前缀 / 动态尾注提示词拼装
│   │   ├── realtime/            # WebSocket 连接中心 (WSHub)
│   │   ├── tts/                 # Fish Audio 语音合成与本地缓存
│   │   ├── world/               # 自主生活调度、后台小剧场、漫游路网、睡眠隔离与衣橱系统
│   │   └── worldbook/           # 世界书引擎（兼容 SillyTavern JSON）
│   └── tests/                   # 后端自动化测试套件
├── frontend/                    # React + Vite + Tailwind 前端 SPA
│   ├── .env.example             # 前端 API 地址、预设与开发代理模板
│   ├── vite.config.ts           # Vite 构建与本地开发代理配置
│   ├── src/
│   │   ├── pages/               # 小镇地图、聊天室、手机、日程、回忆录、衣橱、画廊、世界书、模型设置、保活体检等页面
│   │   ├── components/          # 通用业务与设置面板组件
│   │   ├── lib/                 # API 封装、服务器预设解析、原生桥接与前端工具
│   │   └── stores/              # Zustand 全局状态管理
│   └── e2e/                     # 端到端回归测试脚本
├── mobile/                      # Capacitor 8 Android 16 伴侣工程
│   ├── README.md                # Android 构建、动态明文白名单、原生桥接与保活指南
│   ├── capacitor.config.ts      # Capacitor 配置（Edge-to-Edge SystemBars）
│   ├── android/                 # Android 16 原生工程（Kotlin 推送服务、AppUpdater、local.properties.example）
│   └── scripts/                 # APK 静态合规校验、APK 与 Web OTA 原子发布脚本
├── deploy/                      # 自托管生产运维配置
│   ├── caddy/rp-town.caddy      # Caddy 反向代理片段（:8411 Web / :8416 ntfy）
│   ├── ntfy/server.yml          # 私有 deny-all ntfy 配置模板
│   ├── systemd/                 # rp-town、rp-town-backup(.timer) 与 ntfy systemd 单元
│   └── scripts/                 # deploy.sh / backup.sh / restore.sh 运维脚本
└── docs/
    └── NAI_MAP_PROMPTS.md       # 手绘小镇地图与房间背景图生图提示词手册
```

---

## 5 分钟本地快速启动

### 前置依赖

- **Python** `>= 3.12` 与 [`uv`](https://docs.astral.sh/uv/)（或 `pip`）
- **Node.js** `>= 20` 与 [`pnpm`](https://pnpm.io/)

### 1. 克隆仓库并准备环境变量

```bash
git clone https://github.com/LinYoNv/tide-town.git
cd tide-town
cp .env.example .env
```

编辑根目录 `.env`，设置登录强口令（例如 `RP_TOWN_PASSWORD=你的强密码`）。

> [!WARNING]
> **生产安全警示**：未设置 `RP_TOWN_PASSWORD` 时，首次启动仅用于本地开发回退弱口令 `rp-town-dev` 并写入数据库哈希。任何局域网或公网部署都**必须**在首次启动前设置高强度 `RP_TOWN_PASSWORD`，且严禁将 `.env`、`app.secret` 或任何 API Key 提交到 Git 仓库。

### 2. 启动后端服务

```bash
cd backend
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8410 --workers 1 --env-file ../.env
```

> 单进程 `--workers 1` 为必须项，用于避免多进程争用 SQLite WAL 与内存索引。启动后可访问 `http://127.0.0.1:8410/api/health` 确认返回 `{"status":"ok","db":"ok",...}`。

### 3. 启动前端开发服务器

另开一个终端窗口：

```bash
cd frontend
pnpm install
pnpm run dev
```

浏览器打开 **`http://127.0.0.1:15173`**（Vite 默认已将 `/api` 与 WebSocket 代理至 `http://127.0.0.1:8410`）。

如希望后端单端口托管静态站点，运行 `pnpm run build` 后直接访问 **`http://127.0.0.1:8410`** 即可。

### 4. 首次初始化

1. 使用 `.env` 中设置的密码登录；
2. 进入 **「设置 → 模型供应方」** 添加你的 OpenAI / Gemini 或兼容接口地址与 API Key（密钥经本地 `app.secret` 加密存储）；
3. 进入 **「角色」** 创建或导入角色卡，回到小镇地图即可开启多角色常驻生活。

---

## 核心环境变量速查表

完整变量列表与注释请参阅 [`.env.example`](.env.example) 与 [`frontend/.env.example`](frontend/.env.example)。

### 后端与运维变量（`.env` / `/etc/rp-town/rp-town.env`）

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `RP_TOWN_PASSWORD` | 空（开发回退 `rp-town-dev`） | **生产必填强口令**，首次启动写入管理员密码哈希 |
| `RP_TOWN_HOST` | `127.0.0.1` | 后端监听地址（建议仅绑定回环并由反向代理暴露） |
| `RP_TOWN_PORT` | `8410` | 后端监听端口 |
| `RP_TOWN_DATA_DIR` | `./data` | 持久化数据目录（数据库、`app.secret`、媒体与发布包） |
| `RP_TOWN_TIMEZONE` | `Asia/Shanghai` | 小镇默认时区（IANA 名称） |
| `RP_TOWN_FRONTEND_DIST` | `./frontend/dist` | FastAPI 托管的前端静态产物目录 |
| `RP_TOWN_COOKIE_SECURE` | `0` | HTTPS 部署建议设为 `1`，为会话 Cookie 启用 `Secure` |
| `RP_TOWN_CORS_ORIGINS` | 本地 + Capacitor 默认来源 | 允许的 CORS / PNA 来源白名单（逗号分隔） |
| `RP_TOWN_WALK_SECONDS_PER_HOP` | `5.0` | 角色步行漫游每跳耗时（秒，`0` 为瞬移） |
| `RP_TOWN_PERSONA_JUDGE_TIMEOUT_S` | `25.0` | 主动消息人设审查超时（秒） |
| `RP_TOWN_DISABLE_SCHEDULER` | `0` | 设为 `1` 关闭后台调度器（用于测试或只读排查） |
| `RP_TOWN_STA1N_BASE_URL` | 空 | 可选：NovelAI 兼容中转通道默认地址 |
| `RP_TOWN_EXTRA_SFW_KEYWORDS` | 空 | 可选：日程 SFW 过滤追加自定义关键词（逗号分隔） |
| `RP_TOWN_PROTECTED_PORTS` | 空 | 可选：`deploy.sh` 部署前后校验不受影响的既有宿主机端口 |

### 前端构建与开发变量（`frontend/.env.local`，可选）

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `VITE_DEFAULT_API_BASE` | 空 | Android 原生 App 首次启动默认服务端地址；Web 端建议留空走同源 |
| `VITE_SERVER_PRESETS` | 空 | 登录页与体检页的快捷服务器预设（支持 `标签\|URL` 逗号分隔或 JSON 数组） |
| `VITE_DEV_API_PROXY` | `http://127.0.0.1:8410` | `pnpm run dev` 时的 `/api` 代理目标 |

---

## 自托管部署指南（Ubuntu + Caddy + systemd + 私有 ntfy）

生产环境推荐采用「**FastAPI 单 worker 仅监听回环 + Caddy 反向代理 + systemd 守护 + 私有 `ntfy` 兜底 + 每日在线备份**」架构：

- `127.0.0.1:8410` ← Caddy `:8411`（Web 页面、SSE 流式回复与 WebSocket，`flush_interval -1`，**严禁**配置 HTTP Basic Auth 以免破坏移动端 WebView）
- `127.0.0.1:8415` ← Caddy `:8416`（可选：自建私有 `ntfy` 推送服务，`auth-default-access: "deny-all"`）

### 1. 准备依赖与生产环境文件

```bash
# 后端依赖
cd backend && uv sync

# 创建宿主机私有配置（chmod 600，绝不入库）
sudo install -d -m 700 /etc/rp-town
sudo tee /etc/rp-town/rp-town.env >/dev/null <<'EOF'
RP_TOWN_PASSWORD=请替换为高强度随机密码
RP_TOWN_DATA_DIR=/var/lib/rp-town
RP_TOWN_BACKUP_DIR=/var/backups/rp-town
# 若通过 HTTPS 域名或 Tailscale Serve 访问，请取消下行注释：
# RP_TOWN_COOKIE_SECURE=1
EOF
sudo chmod 600 /etc/rp-town/rp-town.env
```

### 2. 预检并执行一键幂等部署

```bash
# 只读干跑：校验磁盘空间、脚本语法、systemd 单元与合并后的 Caddyfile（零宿主机修改）
bash deploy/scripts/deploy.sh --dry-run

# 正式部署：构建前端、按实际路径安装 systemd 单元、无损合并 Caddy 托管块并做健康验收
sudo bash deploy/scripts/deploy.sh
```

> `deploy.sh` 仅读写 `/etc/caddy/Caddyfile` 中 `# >>> RP-TOWN-MANAGED-START >>>` 至 `# <<< RP-TOWN-MANAGED-END <<<` 标记块，对宿主机既有配置做字节级无损校验；如需保护同机其他端口，可在 `/etc/rp-town/rp-town.env` 中设置 `RP_TOWN_PROTECTED_PORTS="80 443"`。

### 3. 配置私有 `ntfy` 推送（可选）

如果希望在 Android App 被系统清理或断网时仍有可靠推送兜底，安装 `ntfy` 后部署 `deploy/ntfy/server.yml`（可通过 `deploy.sh --with-ntfy` 自动安装单元），并初始化专用账号与令牌：

```bash
sudo ntfy user add --role=admin admin
sudo ntfy user add push_bot
sudo ntfy access push_bot "your-private-topic" rw
sudo ntfy token add push_bot
```

随后在网页端 **「设置 → 语音与主动推送」** 填入你的 `ntfy` 服务地址、主题名与访问 Token 即可。

### 4. 自动在线备份与恢复

部署后自动启用的 `rp-town-backup.timer` 会在每日 `04:30` 调用 `deploy/scripts/backup.sh`：
- 使用 SQLite 在线 `Connection.backup()` API 安全导出运行中的 WAL 数据库，并立即执行 `PRAGMA integrity_check`；
- 将数据库、`app.secret` 与 SHA-256 清单打包为 `rp-town-backup-<TS>.tar.gz`（权限 `600`），同步打包持久化媒体目录（排除可重建的 `audio/` 缓存）为 `media-<TS>.tar.gz`；
- 默认滚动保留最新 `5` 份归档。

手动备份与恢复：

```bash
# 手动触发一次在线备份
sudo bash deploy/scripts/backup.sh

# 停服后安全恢复（自动校验 SHA-256、防路径穿越与 PRAGMA integrity_check）
sudo systemctl stop rp-town.service
sudo bash deploy/scripts/restore.sh --archive /var/backups/rp-town/rp-town-backup-<TS>.tar.gz --force
sudo systemctl start rp-town.service
```

---

## Android 16 伴侣 App 与 2 秒 Web OTA 热更新

完整构建细节、原生桥接契约与系统后台保活白名单请参阅 [`mobile/README.md`](mobile/README.md)。

### 1. 可选本地配置（均已 `.gitignore`）

- **`frontend/.env.local`**（参考 [`frontend/.env.example`](frontend/.env.example)）：可按需填入默认服务端地址 `VITE_DEFAULT_API_BASE` 与登录页快捷预设 `VITE_SERVER_PRESETS`；留空也可在 App 内手动填写并保存。
- **`mobile/android/local.properties`**（参考 `mobile/android/local.properties.example`）：填写本机 `sdk.dir`；若需连接局域网/私网明文 HTTP 服务，可追加：
  ```properties
  rp.cleartextHosts=198.51.100.20,203.0.113.10
  ```
  Gradle 构建期会自动校验主机名并生成受限的 `network_security_config_local.xml`（仅放行上述主机且 `includeSubdomains="false"`），其余域名始终强制系统 CA HTTPS；未配置时仓库基线仅放行 `127.0.0.1` 与 `localhost`，零配置即可直接编过。

### 2. 构建 Debug APK

需准备 **JDK 21** 与 **Android SDK API 36**（`platforms;android-36` + `build-tools;36.0.0`）：

```bash
cd mobile
pnpm install
pnpm run build:sync
cd android
./gradlew assembleDebug
```

产物位于 `mobile/android/app/build/outputs/apk/debug/app-debug.apk`。发布或侧载前可运行 `bash mobile/scripts/verify_apk_m5_01.sh` 校验 `targetSdk=36`、`remoteMessaging` 前台服务声明与零 `dataSync` 合规红线。

### 3. 2 秒 Web OTA 热更新

日常仅修改前端界面或交互逻辑时，无需重编 APK，直接发布增量 Web Bundle 即可让已安装的 Android App 秒级热更：

```bash
cd frontend && pnpm run build
cd ..
bash mobile/scripts/publish_web_bundle.sh --changelog "界面优化与体验改进"
```

该脚本会将 `frontend/dist` 确定性打包为 `tide-town-web-*.zip` 并原子更新 `${RP_TOWN_DATA_DIR}/releases/web-latest.json`（含 SHA-256 校验与 `min_native_version_code` 门槛）。App 内打开即可自动发现更新、校验解压并平滑切换；如新包启动异常，`AppUpdaterPlugin` 会在 WebView 初始化前自动回滚至安全版本。

---

## 安全与隐私说明

- **本地数据主权**：全部对话记录、长期记忆、世界书、自定义底图、衣橱与生成图片均存储于你掌控的 `RP_TOWN_DATA_DIR`（目录权限 `0700`）。
- **静态加密与最小暴露**：模型供应方、生图与推送 API Key 使用本地主密钥 `app.secret` 加密落库，后端接口绝不回显明文密钥；登录接口内置单 IP 滑动窗口防爆破限流。
- **HTTPS 优先**：推荐通过 Caddy 自动 TLS 或 Tailscale Serve 以 HTTPS 暴露服务并开启 `RP_TOWN_COOKIE_SECURE=1`。
- **防误提交保障**：根目录与 Android `.gitignore` 已默认拦截 `.env`、`.env.local`、`local.properties`、`app.secret`、`*.db`、`*.apk`、`*.keystore`/`*.jks` 及构建产物，提交前请仍使用 `git status` 复核。

---

## 许可协议与使用声明

- 本项目基于 [PolyForm Noncommercial License 1.0.0](LICENSE) 发布：允许个人学习、非商用自托管部署与二次修改，**严禁用于任何商业用途**（包括但不限于直接售卖源码/安装包、商业付费代部署、搭建收费站点/SaaS 或商业套壳分发）。
- 仓库内置的默认地图与房间底图素材（`backend/assets/map-defaults/`）仅限随本项目个人非商用使用，禁止单独提取商用或转售。
- 二次分发或修改本项目时，必须保留完整许可协议与以下必要声明：

```text
Required Notice: Copyright (c) 2026 LinYoNv (https://github.com/LinYoNv/tide-town)
```

- 如需商业使用授权，请在 GitHub 仓库联系作者 `LinYoNv` 另行获取书面授权。
