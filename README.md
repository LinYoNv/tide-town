<div align="center">

# 潮汐小镇 · Tide Town

**一座角色 24 小时自己生活、会串门换装写日记、你随时可以推门加入群聊的自托管私密 AI 伴侣小镇**

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-4F46E5?style=flat-square)](CHANGELOG.md)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-EA580C?style=flat-square)](LICENSE)
[![Python 3.12+ / FastAPI](https://img.shields.io/badge/Python%203.12%2B-FastAPI-3776AB?style=flat-square&logo=python&logoColor=white)](backend/pyproject.toml)
[![React 19 / TypeScript](https://img.shields.io/badge/React%2019-TypeScript%205.8-61DAFB?style=flat-square&logo=react&logoColor=black)](frontend/package.json)
[![Android 16 / Capacitor 8](https://img.shields.io/badge/Android%2016-Capacitor%208%20%28API%2036%29-3DDC84?style=flat-square&logo=android&logoColor=white)](mobile/README.md)
[![SQLite WAL + FTS5](https://img.shields.io/badge/SQLite-WAL%20%2B%20FTS5-003B57?style=flat-square&logo=sqlite&logoColor=white)](backend/app/db/migrations.py)

[为什么做潮汐小镇](#为什么做潮汐小镇) · [核心能力](#核心能力全景) · [系统架构](#系统架构) · [5 分钟快速启动](#5-分钟本地快速启动) · [自定义世界与地图](#自定义世界观与地图) · [模型路由推荐](#推荐模型路由搭配) · [生产部署](#ubuntu-生产自托管部署) · [Android 16 & 热更新](#android-16-伴侣-app-与-2-秒-web-ota-热更新) · [FAQ](#常见问题排查)

</div>

> [!IMPORTANT]
> **免费声明与防倒卖提示**：本项目由作者免费公开分享，唯一官方仓库地址为 [github.com/LinYoNv/tide-town](https://github.com/LinYoNv/tide-town)。**严禁任何形式的商业售卖、付费打包/代部署、闲鱼/淘宝等平台倒卖以及商业化收费托管**。如果你是通过付费购买获得本项目，请立即申请退款！

---

## 为什么做潮汐小镇

传统的 AI 聊天工具大多是「你发一句、它回一句」的孤立对话框——关掉窗口，世界就彻底静止了。

**潮汐小镇（Tide Town）** 想做的是另一件事：把你的服务器变成一座安静运转的 24 小时私密小镇。角色们各自拥有独立的日常作息、记忆与衣橱，会在不同时间沿着地图路网串门漫游、在没你参与时触发幕后小剧场、在睡前写下只属于自己的日记；你在客厅或手机群聊里开口时，同场的多位角色会像真人群聊一样自然读空气、接梗回嘴，也随时把话筒交回给你；如果她们已经熟睡，消息不会出戏秒回，而是等到自然醒来后再一条条补回你发在手机上的留言。

---

## 核心能力全景

| 能力模块 | 核心特性一览（`v1.0.0`） |
|---|---|
| **多角色读空气 & 接力导演裁判** | 解除单轮每人仅发言一次的限制，支持 `A → B → A` 自然回嘴拌嘴（单人上限 2 次，严禁 `A → A` 连发）与 3+ 人同房/手机群聊多轮接梗；`air_judge_a` 负责初始选人、`air_judge_b` 担任 1 秒级极简接力导演裁判（支持与 `0ms` 纯规则模式一键切换）；跨协议自动注入关思考并在不兼容中转上安全降级缓存；支持当面与群聊房间级**随时插话打断**，同一角色多气泡独立渲染。 |
| **多世界观与双层可编辑地图** | 内置经典「潮汐小镇」并支持创建、导入与原子切换任意多套自定义世界（历史消息、世界书与角色卧室按世界无损隔离），内置 **5 套视觉主题皮肤**（暖纸绘本 / 赛博霓虹 / 水墨国风 / 星轨学院 / 哥特绯红）；支持应用内 **AI 建图与批量补图** 及外部 Agent 标准地图包（`.json`/`.zip`）一键导入；**L1 全景地图**支持四时段氛围光影与坐标拖拽，**L2 建筑多楼层户型**支持自由新增楼层（含 `B1` 秘密空间），缺图自动降级为动态通用简图 SVG 立即可玩。 |
| **24h 自主作息与生活感** | 后台分钟级调度器（`BackgroundLifeScheduler`）按真实时区自动规划每日 24 小时行程与换装；角色离线同处一室时自发上演**幕后小剧场**（`BackstageService`），夜间自动沉淀第一人称**每日日记**；**睡眠门禁（`RestGate`）**严格隔离当面与手机频道，角色熟睡不出戏，醒来后自动补回未读手机消息并推送通知。 |
| **五层长期记忆 + 世界书 + KV-Cache** | 按 `character_id` 硬隔离的五层记忆架构（`pinned` 置顶印记 · `atom` 原子事实/偏好/关系 · `episodic` 情节事件 · `self_experience` 主观小经历 · `diary` 日记），结合 `jieba` 分词（保留否定词）、SQLite FTS5 与可选 `numpy` 向量检索/重排（故障平滑降级 FTS5）、防污染门禁与一句话记忆整理（支持撤销）；兼容 **SillyTavern JSON 世界书**导入导出；提示词采用「静态前缀 + 动态尾注」分离优化 KV-Cache，内置 **Prompt Inspector** 与 **Wire Inspector** 实时透视报文。 |
| **衣橱换装 + 双轨参考图生图** | 支持角色多套服装管理、聊天赠衣自动入柜与随日程自动换装；对话内自拍/场景生图（`auto` / `scene` / `selfie`）支持**角色参考图 + 主角形象参考图**双轨联动，兼容 **NovelAI 原生**、**NovelAI 兼容中转** 与 **OpenAI Image（`gpt-image-1` 等）**，内置 6 套画风预设与可自定义画师槽位。 |
| **全链路语音 TTS + 私有 `ntfy` 主动推送** | 集成 **Fish Audio** 语音合成（`s2.1-pro` / `s2-pro` / `drama-3` / `speech-1.6`），内置 RP 旁白正则清洗、情绪标签保留与 500MB 本地 LRU 缓存；角色主动联系前经过 **Fail-Closed 人设一致性审查（`PersonaJudge`）**，优先走 Android 原生 OkHttp WebSocket（带 ACK 回执），离线或 20 秒 ACK 超时自动降级至自托管私有 `ntfy`。 |
| **Android 16 伴侣 App + 2 秒 Web OTA** | 基于 **Capacitor 8（`compileSdk=36` / `targetSdk=36`）** 复用前端静态产物，完整支持 Android 16 强制 Edge-to-Edge 安全区与 `remoteMessaging` 前台推送保活（严格零 `dataSync`）；日常前端更新无需重编 APK，发布增量 ZIP 后 App 内置 `AppUpdater` 校验 SHA-256 与最低原生版本并 2 秒原子热更，异常自动回滚防变砖。 |
| **安全优先与零锁定开源架构** | 单用户强口令鉴权 + 单 IP 滑窗防爆破限流 + `app.secret` 加密落库 API Key（接口零回显）；仓库零硬编码第三方中转域名、私有 IP 或默认凭据，前端服务地址由 `frontend/.env.local` 或 App 内动态配置，Android 明文主机白名单由 `local.properties`（`rp.cleartextHosts`）构建期注入。 |

---

## 系统架构

```mermaid
flowchart TD
  subgraph Clients["客户端层"]
    WEB["Web SPA (React 19 / Vite 6 / Tailwind 4)"]
    APP["Android 16 伴侣 App (Capacitor 8 API 36)"]
    OTA["AppUpdater 热更新 (SHA-256 原子切换 / 自动回滚)"]
    FGS["CompanionPushService (remoteMessaging / OkHttp WS)"]
    APP --> OTA
    APP --> FGS
  end

  subgraph Edge["边缘接入层 (可选生产部署)"]
    CADDY_WEB["Caddy 反向代理 (:8411 / flush_interval -1)"]
    CADDY_NTFY["Caddy 私有推送代理 (:8416)"]
  end

  subgraph Backend["FastAPI 单 Worker 核心引擎 (127.0.0.1:8410)"]
    API["REST / SSE / WS 网关 (口令鉴权 + 滑窗防爆破)"]
    AIR["多角色读空气与接力导演 (AirCoordinator + TurnOrchestrator)"]
    PROMPT["KV-Cache 提示词拼装 (静态前缀 + 动态尾注 + 世界书)"]
    WORLD["24h 自主生活引擎 (排班 / 漫游 / 幕后小剧场 / 日记 / 睡眠门禁)"]
    MEM["五层角色隔离记忆 (SQLite FTS5 + jieba + numpy 向量桶)"]
    MEDIA["衣橱换装 / 双轨生图 / Fish Audio TTS 缓存"]
    PUSH["主动推送引擎 (PersonaJudge + PushDispatcher)"]
    REL["OTA 发布服务 (web-latest.json / android-latest.json)"]
  end

  subgraph Storage["本地数据主权 (RP_TOWN_DATA_DIR)"]
    DB[("SQLite WAL + FTS5 (rp_town.db)")]
    SEC["主密钥与持久化资产 (app.secret / uploads / map-assets / releases)"]
  end

  subgraph Upstream["外部模型与可选推送 (全部由用户自配)"]
    LLM_MAIN["主力对话模型 (chat_main / OpenAI / Gemini)"]
    LLM_JUDGE["极速小模型路由 (air_judge_a / air_judge_b / utility_default)"]
    IMG_TTS["生图与语音服务 (NovelAI / OpenAI Image / Fish Audio)"]
    NTFY["自托管私有 ntfy (127.0.0.1:8415 / deny-all)"]
  end

  WEB -->|"HTTP / SSE / WS"| CADDY_WEB
  FGS -->|"Bearer WS + ACK"| CADDY_WEB
  OTA -->|"Web Bundle ZIP"| CADDY_WEB
  CADDY_WEB --> API

  API --> AIR
  API --> WORLD
  API --> MEDIA
  API --> REL
  AIR --> PROMPT
  AIR --> MEM
  WORLD --> MEM
  WORLD --> PUSH

  AIR -->|"初始选人 + 接力裁决 (自动关思考)"| LLM_JUDGE
  PROMPT -->|"流式角色回复"| LLM_MAIN
  MEDIA --> IMG_TTS
  PUSH -->|"优先 WS 推送 + ACK"| API
  PUSH -->|"离线或 20s 超时降级"| NTFY
  NTFY --> CADDY_NTFY
  CADDY_NTFY -->|"兜底通知"| APP

  API --> DB
  MEM --> DB
  WORLD --> DB
  MEDIA --> SEC
  REL --> SEC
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

编辑根目录 `.env`，设置你的登录强口令（例如 `RP_TOWN_PASSWORD=你的强密码`）。

> [!WARNING]
> **生产安全警示**：未设置 `RP_TOWN_PASSWORD` 时，首次启动仅用于本地开发回退弱口令 `rp-town-dev` 并写入数据库哈希。任何局域网或公网部署都**必须**在首次启动前设置高强度 `RP_TOWN_PASSWORD`，且严禁将 `.env`、`app.secret` 或任何 API Key 提交到 Git 仓库。

### 2. 启动后端服务

```bash
cd backend
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8410 --workers 1 --env-file ../.env
```

> `--workers 1` 为必须项，用于避免多进程争用 SQLite WAL 与内存向量/房间状态索引。启动后访问 `http://127.0.0.1:8410/api/health` 确认返回 `{"status":"ok","db":"ok",...}`。

### 3. 启动前端开发服务器（或单端口托管）

另开一个终端窗口：

```bash
cd frontend
pnpm install
pnpm run dev
```

浏览器打开 **`http://127.0.0.1:15173`**（Vite 默认已将 `/api` 与 WebSocket 代理至 `http://127.0.0.1:8410`）。

若希望后端单端口托管静态站点，运行 `pnpm run build` 后直接访问 **`http://127.0.0.1:8410`** 即可。

### 4. 首次初始化

1. 使用 `.env` 中设置的密码登录；
2. 进入 **「设置 → 模型供应方」** 添加支持 OpenAI Chat / OpenAI Responses / Gemini Native 协议的供应方与 API Key（密钥经本地 `app.secret` 加密落库）；
3. 按下方推荐搭配绑定 `chat_main` 与 `utility_default`（以及可选的 `air_judge_a` / `air_judge_b`）；
4. 进入 **「角色」** 创建或导入角色卡，回到小镇地图即可开启 24 小时多角色生活。

---

## 自定义世界观与地图

除内置默认世界 **「潮汐小镇（`tide_town`）」** 外，你可以随时新建、导入并原子切换多套完全不同的世界观与地图（如星轨学院、赛博夜城、水墨江湖、哥特庄园等）。切换世界会自动保存每个世界的角色位置与卧室档案，**绝不删除或破坏既有潮汐小镇的历史消息、记忆与世界书**。

### 方式 1：应用内可视化 / AI 建图（零代码）

进入 Web 端 **「设置 → 世界与地图 → 创建新世界」**：
- **AI 规划建图**：输入一句话世界观灵感，选择 5 套视觉主题皮肤（`warm_paper` / `cyber_neon` / `ink_wash` / `starry_academy` / `gothic_crimson`），内置 AI 自动生成完整世界提示词、多场所/多楼层/房间布局、排班隐私角色、随世界词条与英文生图提示词；
- **一键补图或简图即玩**：如已配置生图引擎，可一键后台批量补全总览图、楼层平面图与房间背景图；未配置生图或暂不传图时，自动降级为**动态通用简图 SVG**，同样 100% 立即可玩，后续随时可拖拽微调坐标或上传自定义底图。

### 方式 2：外部 Agent 生成 + 一键导入（生成完直接用）

更习惯用 **Claude / ChatGPT / Cursor / Antigravity** 等外部 Agent 深度共创世界观？完整协议、字段说明、最小可用 JSON 范例与**可直接复制发给外部 Agent 的提示词模板**已整理在：

👉 **[`docs/WORLD_PACK_SPEC.md`](docs/WORLD_PACK_SPEC.md)（外部 Agent 世界地图包规范与提示词手册）**

1. **直接复制提示词模板**发给你的外部 Agent，按偏好生成标准 `tide-town-world-pack` v1 格式的 `.json` 或含图 `.zip` 地图包；
2. 在 Web 端 **「设置 → 世界与地图 → 创建新世界 → 导入地图包」** 上传文件即可生效，或让外部 Agent 直接通过 3 条 REST API 自动化完成：

```bash
# 1. 登录获取 30 天 Bearer Token（占位地址与密码请按实际替换）
TOKEN=$(curl -sS -X POST "http://127.0.0.1:8410/api/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"password":"<YOUR_PASSWORD>","device_name":"world-agent","device_type":"web","issue_token":true}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['token'])")

# 2. 预检校验（dry_run=true 零写入，返回精确 errors[{path, message}] 供 Agent 自修复）
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/import?dry_run=true" \
  -H "Authorization: Bearer ${TOKEN}" -H "Content-Type: application/json" --data-binary @my-world.json

# 3. 正式导入并立即激活（同样支持 -F "file=@my-world.zip" 上传含图压缩包）
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/import?activate=true" \
  -H "Authorization: Bearer ${TOKEN}" -H "Content-Type: application/json" --data-binary @my-world.json
```

> 跨世界同名场所/房间 ID 会在导入时**自动安全重映射**并返回 `id_remaps`，也可先调 `GET /api/worlds/schema` 拉取机器可读 Schema 或调 `GET /api/worlds/tide_town/export` 导出内置潮汐小镇作为范例。

---

## 推荐模型路由搭配

潮汐小镇支持 **12 条独立模型路由**（同一供应方支持多 Key 分组），建议把「文笔细腻的主力模型」与「低延迟便宜小模型」分工搭配，既保角色扮演质感，又让多人接力保持 1 秒级响应：

| 路由标识 | 用途说明 | 推荐模型类型 | 回落链路与 `v1.0.0` 优化说明 |
|---|---|---|---|
| `chat_main` | 全部角色日常主对话 | 强文笔/强人设旗舰模型（如 Gemini / Claude / GPT / DeepSeek 等主力模型） | **必填**，永不静默降级至小模型；配合静态前缀分离最大化 KV-Cache 命中率 |
| `air_judge_a` | **多角色初始发言选人裁判** | **极速非思考小模型**（如 `flash` / `mini` / `nano` / 轻量高速模型） | 未配时回落 `air_judge_b` → `utility_default`；内置自动关思考（`disable_thinking`） |
| `air_judge_b` | **回复后接力与插话导演裁判** | **极速非思考小模型**（低 TTFT 优先，输出仅 ~15–32 tokens） | `v1.0.0` 新增：仅输出极简 JSON `{"n":"id\|null","s":"banter\|add_on\|answer\|stop"}`；未配时依次回落 `air_judge_a` → `utility_default` → 纯规则 |
| `utility_default` | 默认辅助小模型兜底 | 性价比高的轻量稳定模型 | 所有未单独配置的辅助文本路由均自动回落至此 |
| `schedule_planner` / `schedule_revisor` | 每日 24h 日程规划 / 对话触发动态修订 | 结构化 JSON 稳定的中轻模型 | 未配自动回落 `utility_default` |
| `memory_summarizer` | 长期记忆提炼与每日睡前日记 | 擅长总结与文风保真的中轻模型 | 未配自动回落 `utility_default` |
| `persona_judge` / `backstage` | 主动消息 Fail-Closed 人设质检 / 幕后小剧场 | 理解人设细节的中轻模型 | 未配自动回落 `utility_default` |
| `chat_image_prompt` | 对话场景/自拍生图提示词编写 | 熟悉图像标签的轻模型或主力模型 | 未配自动回落 `utility_default` → `chat_main` |
| `embedding` / `rerank` | 长期记忆语义向量检索 / 候选精排 | 可选（如主流中文 Embedding / Rerank 接口） | 未配置或上游超时会自动平滑降级至 SQLite FTS5，零报错 |

> [!TIP]
> **关于 `v1.0.0` 极速裁判与自动关思考**：
> - `air_judge_a` 与 `air_judge_b` 在内部调用时会自动下发跨协议关闭思考参数（OpenAI Responses `reasoning.effort="none"`、OpenAI Chat `reasoning_effort="none"`、Gemini Native `thinkingConfig.thinkingBudget=0`），避免思考模型把 1 秒裁判拖慢到 5–10 秒；若你的中转接口拒收该字段（返回 HTTP 400/422），后端会**自动剥离参数重试并按模型缓存降级**，无需人工干预。
> - 在 **「设置 → 模型供应方 → 多角色发言控制」** 中可随时热调三项参数（无需重启）：
>   - **多人互动深度（`air_max_bot_chain`）**：`关闭 (0)` / `安静 (1 跳)` / `自然 (2 跳 · 默认)` / `热闹 (3 跳)`（API 上限 `4`）；
>   - **允许同伴互相回嘴（`air_allow_banter`）**：默认开启，支持 `A → B → A` 简短回嘴（单人每轮上限 2 次，严禁同人连发）；
>   - **接力裁决模式（`air_followup_mode`）**：`智能小模型裁判 (judge · 默认)` 或 `纯规则极速 (rule · 0ms 零额外模型调用)`。

---

## 技术栈、目录结构与环境变量

| 层级 | 核心技术 |
|---|---|
| **后端** | Python 3.12+ · FastAPI · Uvicorn（单 worker） · SQLite (`WAL` + `FTS5` + `aiosqlite`) · `httpx[socks]` · `jieba` · `numpy` · `cryptography` · `Pillow` |
| **前端** | React 19 · TypeScript 5.8 · Vite 6 · Tailwind CSS 4 · Zustand 5 · React Router 7 · Lucide Icons |
| **移动端** | Capacitor 8 · Android 16 (`compileSdk=36` / `targetSdk=36`) · Kotlin · OkHttp · Gradle 8.14 |
| **运维部署** | Ubuntu · systemd · Caddy（`flush_interval -1`） · 自托管私有 `ntfy` · SQLite 在线备份脚本 |

<details>
<summary><strong>展开查看完整项目目录结构</strong></summary>

```text
tide-town/
├── .env.example                 # 后端与部署脚本环境变量模板
├── .gitignore                   # 敏感数据、凭据、构建产物与签名密钥忽略规则
├── CHANGELOG.md                 # 版本变更日志（Keep a Changelog）
├── LICENSE                      # PolyForm Noncommercial 1.0.0 非商用许可协议
├── README.md                    # 项目总览与使用指南（本文件）
├── backend/                     # FastAPI 后端服务
│   ├── pyproject.toml           # Python 依赖与 pytest 配置（uv 管理）
│   ├── assets/map-defaults/     # 内置通用无人手绘地图与房间默认底图
│   ├── app/
│   │   ├── config.py            # 环境变量、APP_VERSION 与数据目录配置（默认 ./data）
│   │   ├── main.py              # FastAPI 应用入口、中间件、日志、调度器与 SPA 托管
│   │   ├── api/                 # REST & WebSocket 路由（auth/chat/map/worlds/schedule/memory/wardrobe/image_gen/tts/proactive/app_release 等）
│   │   ├── auth/                # 单人密码认证、滑窗防爆破限流、会话管理
│   │   ├── chat/                # 多角色读空气与接力导演 (AirCoordinator)、时间线与回合编排 (TurnOrchestrator)
│   │   ├── db/                  # SQLite WAL + FTS5 封装、迁移脚本与密钥加密存储
│   │   ├── image_gen/           # NovelAI 原生 / 兼容中转 / OpenAI Image 双轨参考图生图服务
│   │   ├── llm/                 # 统一 LLM 客户端（跨协议关思考降级）、中转兼容层与 Wire Inspector
│   │   ├── memory/              # 五层角色隔离长期记忆分类、FTS5/向量检索、总结与生命周期
│   │   ├── proactive/           # 主动发言引擎、Fail-Closed 人设审查与双通道推送分发器
│   │   ├── prompt/              # KV-Cache 友好静态前缀 / 动态尾注提示词拼装
│   │   ├── realtime/            # WebSocket 连接中心 (WSHub)
│   │   ├── tts/                 # Fish Audio 语音合成、RP 文本过滤与本地 500MB LRU 缓存
│   │   ├── world/               # 自主生活调度、幕后小剧场、漫游路网、睡眠隔离与衣橱系统
│   │   └── worldbook/           # 世界书引擎（兼容 SillyTavern JSON）
│   └── tests/                   # 后端自动化与多角色接力回归测试套件
├── frontend/                    # React + Vite + Tailwind 前端 SPA
│   ├── .env.example             # 前端 API 地址、预设与开发代理模板
│   ├── vite.config.ts           # Vite 构建与本地开发代理配置
│   ├── src/
│   │   ├── pages/               # 小镇地图、聊天室、手机、日程、回忆录、衣橱、画廊、世界书、模型设置、保活体检等页面
│   │   ├── components/          # 通用业务、楼层户型视图与设置面板组件
│   │   ├── lib/                 # API 封装、服务器预设解析、原生桥接与前端工具
│   │   └── stores/              # Zustand 全局状态管理
│   └── e2e/                     # 端到端回归测试脚本
├── mobile/                      # Capacitor 8 Android 16 伴侣工程
│   ├── README.md                # Android 构建、动态明文白名单、原生桥接、Web OTA 与保活指南
│   ├── capacitor.config.ts      # Capacitor 配置（Edge-to-Edge SystemBars）
│   ├── android/                 # Android 16 原生工程（Kotlin 推送服务、AppUpdater、local.properties.example）
│   └── scripts/                 # APK 静态合规校验、APK 与 Web OTA 原子发布脚本
├── deploy/                      # 自托管生产运维配置
│   ├── caddy/rp-town.caddy      # Caddy 反向代理片段（:8411 Web / :8416 ntfy）
│   ├── ntfy/server.yml          # 私有 deny-all ntfy 配置模板
│   ├── systemd/                 # rp-town、rp-town-backup(.timer) 与 ntfy systemd 单元
│   └── scripts/                 # deploy.sh / backup.sh / restore.sh 运维脚本
└── docs/
    ├── NAI_MAP_PROMPTS.md       # 手绘小镇地图与房间背景图生图提示词手册
    └── WORLD_PACK_SPEC.md       # 外部 Agent 世界地图包协议、导入 API 与提示词模板
```

</details>

<details>
<summary><strong>展开查看完整环境变量速查表（后端 .env 与前端 frontend/.env.local）</strong></summary>

完整注释请参阅 [`.env.example`](.env.example) 与 [`frontend/.env.example`](frontend/.env.example)。

#### 后端与运维变量（`.env` / `/etc/rp-town/rp-town.env`）

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `RP_TOWN_PASSWORD` | 空（开发回退 `rp-town-dev`） | **生产必填强口令**，首次启动写入管理员密码哈希 |
| `RP_TOWN_HOST` | `127.0.0.1` | 后端监听地址（建议仅绑定回环并由反向代理暴露） |
| `RP_TOWN_PORT` | `8410` | 后端监听端口 |
| `RP_TOWN_DATA_DIR` | `./data` | 持久化数据目录（数据库、`app.secret`、媒体与发布包） |
| `RP_TOWN_TIMEZONE` | `Asia/Shanghai` | 小镇默认时区（IANA 名称） |
| `RP_TOWN_FRONTEND_DIST` | `./frontend/dist` | FastAPI 托管的前端静态产物目录 |
| `RP_TOWN_COOKIE_SECURE` | `0` | HTTPS 部署建议设为 `1`，为会话 Cookie 启用 `Secure` |
| `RP_TOWN_LOGIN_MAX_ATTEMPTS` | `5` | 单 IP 滑窗登录失败上限 |
| `RP_TOWN_LOGIN_WINDOW_S` | `300` | 登录防爆破滑动窗口时长（秒） |
| `RP_TOWN_CORS_ORIGINS` | 本地 + Capacitor 默认来源 | 允许的 CORS / PNA 来源白名单（逗号分隔） |
| `RP_TOWN_WALK_SECONDS_PER_HOP` | `5.0` | 角色步行漫游每跳耗时（秒，`0` 为瞬移） |
| `RP_TOWN_MINUTE_SYNC_INTERVAL_S` | `60` | 后台分钟级世界状态同步周期（秒） |
| `RP_TOWN_OPS_MAINTENANCE_INTERVAL_S` | `3600` | 低频后台运维检查周期（过期会话清理、孤儿上传 GC、WAL checkpoint） |
| `RP_TOWN_PERSONA_JUDGE_TIMEOUT_S` | `25.0` | 主动消息人设审查超时（秒，范围 `0.05 ~ 120.0`） |
| `RP_TOWN_TRACE_MAX_ROWS` / `RP_TOWN_TRACE_MAX_BYTES` | `300` / `52428800` | Wire Inspector 日志保留条数与总字节上限（默认 50 MiB） |
| `RP_TOWN_UPLOAD_MAX_BYTES` | `10485760` | 单次文件上传大小上限（默认 10 MiB） |
| `RP_TOWN_DISABLE_SCHEDULER` | `0` | 设为 `1` 关闭后台调度器（用于测试或只读排查） |
| `RP_TOWN_STA1N_BASE_URL` | 空 | 可选：NovelAI 兼容中转通道默认地址（未设可在页面填写） |
| `RP_TOWN_EXTRA_SFW_KEYWORDS` | 空 | 可选：日程 SFW 过滤追加自定义关键词（逗号分隔） |
| `RP_TOWN_ENV_FILE` | `/etc/rp-town/rp-town.env` | 可选：运维与发布脚本读取的宿主机环境文件路径 |
| `RP_TOWN_BACKUP_DIR` / `RP_TOWN_BACKUP_KEEP` | `./backups` / `5` | 备份输出目录与滚动保留份数 |
| `RP_TOWN_PROTECTED_PORTS` | 空 | 可选：`deploy.sh` 部署前后校验不受影响的既有宿主机端口 |
| `RP_TOWN_RELEASES_DIR` | `${RP_TOWN_DATA_DIR}/releases` | 可选：Android APK / Web OTA 发布包目录 |

#### 前端构建与开发变量（`frontend/.env.local`，可选）

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `VITE_DEFAULT_API_BASE` | 空 | Android 原生 App 首次启动默认服务端地址；Web 端建议留空走同源 |
| `VITE_SERVER_PRESETS` | 空 | 登录页与体检页的快捷服务器预设（支持 `标签\|URL` 逗号分隔或 JSON 数组） |
| `VITE_DEV_API_PROXY` | `http://127.0.0.1:8410` | `pnpm run dev` 时的 `/api` 代理目标 |

</details>

---

## Ubuntu 生产自托管部署

生产环境推荐采用「**FastAPI 单 worker 仅监听回环 + Caddy 反向代理 + systemd 守护 + 私有 `ntfy` 兜底 + 每日在线备份**」架构：

- `127.0.0.1:8410` ← Caddy `:8411`（Web 页面、SSE 流式回复与 WebSocket，`flush_interval -1`，**严禁**外层叠 HTTP Basic Auth 以免破坏移动端 WebView）
- `127.0.0.1:8415` ← Caddy `:8416`（可选：自建私有 `ntfy` 推送服务，`auth-default-access: "deny-all"`）

### 1. 准备依赖与宿主机配置

```bash
cd backend && uv sync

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

### 2. 预检并一键幂等部署

```bash
# 只读干跑：校验磁盘空间、脚本语法、systemd 单元与合并后的 Caddyfile（零宿主机修改）
bash deploy/scripts/deploy.sh --dry-run

# 正式部署：构建前端、按实际路径安装 systemd 单元、无损合并 Caddy 托管块并做健康验收
sudo bash deploy/scripts/deploy.sh
```

> `deploy.sh` 仅读写 `/etc/caddy/Caddyfile` 中 `# >>> RP-TOWN-MANAGED-START >>>` 至 `# <<< RP-TOWN-MANAGED-END <<<` 标记块，对宿主机既有配置做字节级无损校验；如需保护同机其他端口，可在 `/etc/rp-town/rp-town.env` 中设置 `RP_TOWN_PROTECTED_PORTS="80 443"`。

### 3. 可选私有 `ntfy` 兜底推送与每日在线备份

```bash
# 如已安装 ntfy，可用 deploy.sh --with-ntfy 安装服务，并初始化专用推送令牌：
sudo ntfy user add --role=admin admin
sudo ntfy user add push_bot
sudo ntfy access push_bot "your-private-topic" rw
sudo ntfy token add push_bot
```

随后在网页端 **「设置 → 语音与主动推送」** 填入你的 `ntfy` 地址、主题与 Token。

部署后自动启用的 `rp-town-backup.timer` 会在每日 `04:30` 通过 SQLite 在线 `Connection.backup()` API 安全导出运行中的 WAL 数据库并执行 `PRAGMA integrity_check`，连同 `app.secret` 与媒体目录打包（默认权限 `600`，滚动保留最新 `5` 份）：

```bash
# 手动触发在线备份
sudo bash deploy/scripts/backup.sh

# 停服后安全恢复（自动核验 SHA-256、防路径穿越与完整性校验）
sudo systemctl stop rp-town.service
sudo bash deploy/scripts/restore.sh --archive /var/backups/rp-town/rp-town-backup-<TS>.tar.gz --force
sudo systemctl start rp-town.service
```

---

## Android 16 伴侣 App 与 2 秒 Web OTA 热更新

完整构建细节、原生桥接契约与国内 Android ROM 后台保活白名单请参阅 [`mobile/README.md`](mobile/README.md)。

### 1. 构建 Debug APK（JDK 21 + Android SDK API 36）

可选先复制本地配置（均已被 `.gitignore` 忽略，零配置亦可直接编过）：
- `frontend/.env.local`（参考 [`frontend/.env.example`](frontend/.env.example)）：可选预设 `VITE_DEFAULT_API_BASE` 与 `VITE_SERVER_PRESETS`；
- `mobile/android/local.properties`（参考 [`mobile/android/local.properties.example`](mobile/android/local.properties.example)）：填入本机 `sdk.dir`；若需连接局域网/私网明文 HTTP 服务，可追加 `rp.cleartextHosts=198.51.100.20,203.0.113.10`（Gradle 构建期自动校验主机格式并生成受限白名单，其余域名强制系统 CA HTTPS）。

```bash
cd mobile
pnpm install
pnpm run build:sync
cd android
./gradlew assembleDebug
```

产物位于 `mobile/android/app/build/outputs/apk/debug/app-debug.apk`。侧载前建议运行 `bash mobile/scripts/verify_apk_m5_01.sh` 核验 `targetSdk=36`、`remoteMessaging` 声明与零 `dataSync` 合规红线。

### 2. 2 秒免重装 Web OTA 热更新

日常仅更新前端界面、聊天交互或样式时，**无需重编或侧载 APK**，在服务端执行两行命令即可完成发布：

```bash
pnpm --dir frontend run build
bash mobile/scripts/publish_web_bundle.sh --changelog "v1.0.0 多角色接力与随时插话体验升级"
```

脚本会将 `frontend/dist` 确定性打包为 `tide-town-web-*.zip` 并原子写入 `${RP_TOWN_DATA_DIR}/releases/web-latest.json`（含 SHA-256 摘要与 `min_native_version_code` 门槛）。App 启动后自动发现新包、执行 Zip Slip/压缩炸弹防御与 SHA-256 校验，2 秒内原子切换至新版前端；若新包初始化异常，`AppUpdaterPlugin` 会在 WebView 挂载前自动回滚至上一安全版本。

---

## 常见问题排查

<details>
<summary><strong>1. 多人同房/群聊时觉得接力不够热闹，或者太吵了怎么调？</strong></summary>

进入 **「设置 → 模型供应方 → 多角色发言控制」** 即可实时调节（无需重启）：
- 想让角色多回嘴接梗：把 **多人互动深度** 设为 `自然 (2 跳)` 或 `热闹 (3 跳)`，并保持 **允许同伴互相回嘴** 开启；
- 想彻底安静或省 token：设为 `关闭 (0)` 或 `安静 (1 跳)`，或把 **接力裁决模式** 切至 `纯规则极速 (0ms)`；
- 接力进行中随时可以直接在输入框打字发送插话，后端会立即中止剩余接力跳数并衔接你的新消息。

</details>

<details>
<summary><strong>2. 为什么小模型裁判偶尔慢，或者接入某些中转站会报 HTTP 400？</strong></summary>

- 若 `air_judge_a` / `air_judge_b` 绑定了默认开启长思考的大模型，单次裁判耗时会被思考链拉长；建议为这两条路由绑定低 TTFT 的轻量快速模型（例如各类 `flash` / `mini` / 轻量非思考模型）。
- `v1.0.0` 已为内部裁判自动注入跨协议关思考参数；即使某些兼容中转不认识该字段并返回 HTTP 400/422，后端也会自动剥离重试并写入内存降级缓存，后续请求不再重复试错。

</details>

<details>
<summary><strong>3. 为什么后端必须使用 <code>--workers 1</code> 单进程运行？</strong></summary>

潮汐小镇内置分钟级世界调度器、房间级并发锁、内存 `numpy` 向量检索桶与 WebSocket 连接中心。多 worker 会导致定时任务重复触发、房间状态与内存索引分裂以及 SQLite 写入锁竞争；单 worker 搭配全异步 FastAPI/`aiosqlite` 足以轻松支撑个人自托管的全部并发负载。

</details>

<details>
<summary><strong>4. Android 伴侣 App 连不上局域网 HTTP 服务端？</strong></summary>

为了安全，仓库默认 `network_security_config.xml` 全局禁止明文 HTTP，仅放行 `127.0.0.1` 与 `localhost`。如需直连局域网或内网明文 IP，请在本地 `mobile/android/local.properties` 添加 `rp.cleartextHosts=<你的内网IP或主机>` 后重新执行 `./gradlew assembleDebug`（或更推荐通过 HTTPS 域名 / Tailscale Serve 访问，无需任何明文例外）。

</details>

<details>
<summary><strong>5. 如何自定义全新世界观与地图、用外部 Agent 生成导入，或给小镇换底图与导入世界书？</strong></summary>

- **自定义多世界观 & 外部 Agent 导入**：进入 **「设置 → 世界与地图 → 创建新世界」** 可在应用内使用 AI 建图、挑选 5 套主题皮肤并批量生图；也可将 [`docs/WORLD_PACK_SPEC.md`](docs/WORLD_PACK_SPEC.md) 中的提示词模板直接复制给外部 Agent 生成 `.json`/`.zip` 地图包，通过网页上传或 `POST /api/worlds/import`（支持 `?dry_run=true` 预检与 `?activate=true` 一键激活）立即可用；未配底图时自动降级为动态通用简图 SVG，且跨世界 ID 冲突会自动重映射、不破坏既有潮汐小镇数据。
- **底图替换与多楼层**：在「小镇地图」右上角可直接上传自定义总览底图并拖拽微调建筑坐标；进入建筑内部即可管理/新增楼层（如 `2F`、`B1` 秘密空间）、上传每层户型底图与单间背景图。手绘风格提示词模板见 [`docs/NAI_MAP_PROMPTS.md`](docs/NAI_MAP_PROMPTS.md)。
- **世界书**：进入「知识库 / 世界书」页面，支持直接导入与导出兼容 SillyTavern 标准的 JSON 世界书，地图包也可随世界附带专属 `worldbook_entries`。

</details>

---

## 安全与隐私说明

- **本地数据主权**：全部对话记录、五层长期记忆、世界书、自定义底图、衣橱与生成图片均存储于你掌控的 `RP_TOWN_DATA_DIR`（目录权限 `0700`）。
- **静态加密与最小暴露**：模型供应方、生图与推送 API Key 使用本地主密钥 `app.secret` 加密落库，后端接口绝不回显明文密钥；登录接口内置单 IP 滑动窗口防爆破限流。
- **HTTPS 优先**：推荐通过 Caddy 自动 TLS 或 Tailscale Serve 以 HTTPS 暴露服务并开启 `RP_TOWN_COOKIE_SECURE=1`。
- **防误提交保障**：根目录与 Android `.gitignore` 已默认拦截 `.env`、`.env.local`、`local.properties`、`app.secret`、`*.db`、`*.apk`、`*.keystore`/`*.jks` 及构建产物，提交前请仍使用 `git status` 复核。

---

## 更新日志

完整版本演进与 `v1.0.0` 正式版发布说明请参阅 [`CHANGELOG.md`](CHANGELOG.md)。

---

## 许可协议与使用声明

- 本项目基于 [PolyForm Noncommercial License 1.0.0](LICENSE) 发布：允许个人学习、非商用自托管部署与二次修改，**严禁用于任何商业用途**（包括但不限于直接售卖源码/安装包、商业付费代部署、搭建收费站点/SaaS 或商业套壳分发）。
- 仓库内置的默认地图与房间底图素材（`backend/assets/map-defaults/`）仅限随本项目个人非商用使用，禁止单独提取商用或转售。
- 二次分发或修改本项目时，必须保留完整许可协议与以下必要声明：

```text
Required Notice: Copyright (c) 2026 LinYoNv (https://github.com/LinYoNv/tide-town)
```

- 如需商业使用授权，请在 GitHub 仓库联系作者 `LinYoNv` 另行获取书面授权。
