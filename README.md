<div align="center">

# 潮汐小镇 · Tide Town

**一座角色 24 小时自己生活、会串门换装写日记、你随时可以推门加入群聊的自托管私密 AI 伴侣小镇**

[![Release v1.6.2](https://img.shields.io/badge/Release-v1.6.2-4F46E5?style=flat-square)](CHANGELOG.md)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-EA580C?style=flat-square)](LICENSE)
[![Python 3.12+ / FastAPI](https://img.shields.io/badge/Python%203.12%2B-FastAPI-3776AB?style=flat-square&logo=python&logoColor=white)](backend/pyproject.toml)
[![React 19 / TypeScript](https://img.shields.io/badge/React%2019-TypeScript%205.8-61DAFB?style=flat-square&logo=react&logoColor=black)](frontend/package.json)
[![Android 16 / Capacitor 8](https://img.shields.io/badge/Android%2016-Capacitor%208%20%28API%2036%29-3DDC84?style=flat-square&logo=android&logoColor=white)](mobile/README.md)
[![SQLite WAL + FTS5](https://img.shields.io/badge/SQLite-WAL%20%2B%20FTS5-003B57?style=flat-square&logo=sqlite&logoColor=white)](backend/app/db/migrations.py)

[为什么做潮汐小镇](#为什么做潮汐小镇) · [核心能力](#核心能力全景) · [系统架构](#系统架构) · [5 分钟快速启动](#5-分钟本地快速启动) · [自定义世界与地图](#自定义世界观与地图) · [模型路由推荐](#推荐模型路由搭配) · [QQ 手机桥接](#qq-手机桥接可选) · [生产部署](#ubuntu-生产自托管部署) · [Android 16 & 热更新](#android-16-伴侣-app-与-2-秒-web-ota-热更新) · [FAQ](#常见问题排查) · [问题反馈与 QQ 群](#问题反馈与交流群)

</div>

> [!IMPORTANT]
> **免费声明与防倒卖提示**：本项目由作者免费公开分享，唯一官方仓库地址为 [github.com/LinYoNv/tide-town](https://github.com/LinYoNv/tide-town)。**严禁任何形式的商业售卖、付费打包/代部署、闲鱼/淘宝等平台倒卖以及商业化收费托管**。如果你是通过付费购买获得本项目，请立即申请退款！

---

## 为什么做潮汐小镇

传统的 AI 聊天工具大多是「你发一句、它回一句」的孤立对话框——关掉窗口，世界就彻底静止了。

**潮汐小镇（Tide Town）** 想做的是另一件事：把你的服务器变成一座安静运转的 24 小时私密小镇。角色们各自拥有独立的日常作息、记忆与衣橱，会在不同时间沿着地图路网串门漫游、在没你参与时触发幕后小剧场、在睡前写下只属于自己的日记；你在客厅或手机群聊里开口时，同场的多位角色会像真人群聊一样自然读空气、接梗回嘴，也随时把话筒交回给你；如果她们已经熟睡，消息不会出戏秒回，而是等到自然醒来后再一条条补回你发在手机上的留言。

---

## 核心能力全景

| 能力模块 | 核心特性一览（v1.6.2） |
|---|---|
| **专用决策模型体系 & 多角色读空气** | 新增全局专职决策路由 **`decision_default`**（原生支持 **SystemOne / Jev / Decider** 与 **Gemini Decisions** 双协议，通用供应商亦可自动识别兼容决策模型路由，严格隔离绝不混用普通聊天模型），0 思考 1~2 秒输出结构化判定，并配 **Decision Inspector** 可视化透视；统一驱动多角色读空气与 `A → B → A` 接力拌嘴（`air_judge_a` / `air_judge_b` 双路竞速且留空自动继承 `decision_default`，内置接力防复读与礼貌反问克制）、群聊唤醒词与裸名提及 **Level 4 语义消歧与 `address_all` 广播**、单次前向的**后处理门控批处理**（日程修订、换装/赠衣、自动生图、记忆整理、语义情绪归因，0ms 主聊 TTFT）、电视选片/到场偶遇门控与 **`PersonaJudge`**；新增当面聊/手机聊输入框**「AI 帮写 / 扩写」**（空白一键代写、草稿按风格润色，不自动发送且支持换一条/撤销/随时中止，零主聊 KV-Cache 破坏；「模型供应商与分配」页提供专属路由 `chat_assist`、4 套开箱扩写预设与自定义扩写提示词）；保留主/备双模型回退、30 秒首字超时零双等切换、房间级随时插话打断、`@` 角色联想、草稿防丢与撤回二次确认。 |
| **手机/QQ 真人打字模式 & QQ 手机桥接（OneBot v11）** | 手机私聊、家庭群与 QQ 频道支持可开关的**「手机真人打字模式」**（零 KV-Cache 破坏）：自动暂停角色卡括号动作与心理演出、允许极短句并克制句尾反问，支持流式 **1~3 条短气泡按自然打字节奏拆条连发**（中途插话自动打断余下气泡，重生成失败原子恢复整组旧气泡）与跨端 **2.2 秒通用攒句防抖**（含 6.5 秒防饿死上限、告别短句即时发送）；内置 **OneBot v11 反向 WebSocket** 服务端（兼容 NapCatQQ 等协议端），无需暴露额外端口即可将手机 QQ 与小镇手机私聊/家庭群实时互通；支持**单小号多角色**（角色专属 2 人小群 + 全员家庭群 + 私聊 `/切` `/列表` `/状态` 快捷指令 + 共享私聊自动跟随、引用精准路由与连发仅首条标名）与**多小号独立绑定**双模式；支持文本、图片（SSRF 安全拉取）与 Fish Audio 语音条双向同步、主动消息直达 QQ（可选抑制重复 `ntfy` 并自动兜底），采用 AES-256-GCM 加密 Access Token 与主人 QQ 白名单强鉴权。 |
| **用户委托小剧场 & 实景房间旁观（DB v16）** | 聊天中自然委托角色「帮我去问问/转告/找她聊聊」时，由决策模型优先识别意图并在后台异步执行角色间手机私信、同房交流或先走过去再谈的定向互动（`directed_scenes`，DB v16）；你身处现场或推门进入房间时可**实时流式旁观**互动并收到人设化主动汇报，严守可见性隔离、睡眠门禁与免打扰规则。 |
| **24h 自主作息、合餐协调、准点履约与穿衣规整** | 后台分钟级调度器按真实时区、农历/节气/调休与用户纪念日规划 24 小时行程；支持按需 **15 分钟精细子时段排班**、**同居合餐防重复做饭协调**（轮流主厨 + 串行规划）、**60 秒准点「答应叫我 / 提醒我」`UserPromise` 履约闭环**（支持改期/取消、步行在途到达后兑现，并隔离上游 HTTP 429 等瞬时故障避免误锁主动冷却）；新增**切场景/出门前穿衣规整判定**——若当前未着衣、衣衫不整或穿睡衣外出，角色在准备阶段仍位于原房间整理衣衫或换上应季外出服（广播 `outfit.updated`）后再动身，极速邀约会压缩穿衣准备及步行耗时，决策兜底采用有限超时 fail-open，关闭步行或将对应穿衣耗时设为 `0` 时按配置策略执行，地图/顶栏与实时提示词同步感知；保留「你送我的那件」穿搭情感回响、热聊留房与统一睡眠门禁。 |
| **客厅刷视频分享、`<move>` 极速赴约与到场偶遇** | 可选**「一起看电视」扩展**支持网页直链、同屏伴看与**客厅无登录刷视频主动推荐分享**（过滤付费/广告/资讯分区，去八股自然分享、支持共看留房与片单沉淀回忆录）；主对话回复内置流式隐形 `<move>` 标签，既响应「过来找我」极速赴约，又支持**当面同房同行纯语义同步切房**（扩展 `<move room="..." together="true" />` 与 `move_with_user` 纯语义判定，同房聊天带角色此刻一同前往他处且角色未拒绝时原子共抵目标房间并自动切换聊天室，不误移旁观角色，并同步加固手动切房跨整点跟随与异步落盘补跟）；角色物理走进你所在房间时触发**到场偶遇自然打招呼**（区分邀约赴约与随机偶遇，带防抖聚合与防刷屏冷却），并内置同城空间守卫防止同房误发异地私信。 |
| **多世界观、昼夜全站深色自适应与温暖质感** | 内置经典「潮汐小镇」并支持创建、AI 建图与导入任意多套自定义世界（历史消息、世界书、对话生图与回忆录按世界及化身严格隔离），内置 **5 套视觉主题皮肤**：赛博霓虹 / 星穹学院 / 绯夜哥特深色主题全站深色适配，暖纸（`warm_paper`）与水墨（`ink_wash`）在进入夜晚（`20:00–05:00` 自动或手动「深夜」）时全站顶部栏、底部导航、抽屉、设置页与对话界面自动切换专属高对比度**暖汐夜境 / 月影松墨**深色界面（支持首屏防白闪与设置页开关，白天像素零改动）；**L1 总览地图**支持昼夜双层平滑 Crossfade、极克制纯 CSS 天气/萤火虫/花瓣微层与全站「当前所在」活体传送门；**L2 多楼层户型**支持自由新增楼层，全景底图与楼层平面图支持无损切扁平/一键恢复原图，且重置或删除自定义底图提供二次确认防护；首页内置**客厅冰箱贴（明日小纸条）**与新手开镇引导卡。 |
| **动图关键帧压缩、KV-Cache 安全上下文护栏与五层长期记忆** | 新增 **AstrBot 风格视觉预处理**：原图/动图原样留存磁盘，发往模型前自动将 GIF / 动图 WebP / APNG 采样最多 9 帧拼为静态关键帧拼图（`<= 1200px` / `<= 512 KiB`）并压缩静态大图，彻底杜绝动图撑爆上下文；历史图片按最近用户轮次严格衰减；新增 **KV-Cache 零破坏阶梯式滚窗桥接摘要**（仅窗口滑出时写入动态尾注，100% 保持 `static_prefix` 缓存命中）与可配置 **32K 单次请求输入 Token 硬护栏**（4 阶渐进降级）；按 `character_id` 硬隔离的五层记忆架构（`pinned` / `atom` / `episodic` / `self_experience` / `diary`），支持**记忆日期标签、自动清理已过期计划类记忆**与每日日记自动向量化；结合 `jieba` 分词、SQLite FTS5 与专用 **`openai_embeddings` / `openai_rerank`** 混合检索；内置**「她眼中的我们」羁绊温度册**、**潮汐回忆录**以及 **Prompt & Decision Inspector**。 |
| **角色生态、衣橱换装与多引擎双轨生图** | 支持 **SillyTavern PNG v2/v3 角色卡一键入镇**与**潮汐带图完整角色包（`.zip`）脱敏导入导出**；支持角色一键停用封存与随时唤醒（休眠期间立即中止后台活动与约定、零删除封存记忆/聊天记录/日记与衣橱，手机页可折叠只读回顾旧聊天）；支持衣橱管理、对话赠衣自动入柜、NAI V5 上身图一致参考闭环与随日程自动换装，以及**自由穿搭（每角色独立开关、9 部位单件分层搭配/临时脱下与原样穿回/单品收藏复用/旧套装拆分到草稿核对/一键存为套装）与可选 AI 自主单件换装（`free_change`，默认双开关关闭、带 CAS 与出门穿衣规整联动）**；对话内自拍/场景生图（`auto` / `scene` / `selfie`）支持**角色参考图 + 主角形象参考图**双轨联动及房间固定场景锚点，完整兼容 **NovelAI 原生**、**NovelAI 兼容中转**、**OpenAI Image** 与 **MOSS Image（星桥自部署）** 四套独立生图渠道——其中 **MOSS Image** 原生支持免费 `/v1/loras` 特殊 LoRA 目录拉取（含 `X-New-API-Group` 隐藏组支持、分类/搜索/收藏与多 LoRA 权重混用）、人物一致性单/多参考图编辑 LoRA 自动保护、三档质量联动、采样/调度/光学后期微调及算力预算护栏。 |
| **全链路语音 TTS + 多通道主动推送** | 集成 **Fish Audio** 语音合成（`s2.1-pro` / `s2-pro` / `drama-3` / `speech-1.6`），内置 RP 旁白正则清洗与 500MB 本地 LRU 缓存；主动消息涵盖换房分享、纪念日首醒祝福、低落余韵记挂与准点约定履约，严守同房防撞车与 **Fail-Closed 人设审查（`PersonaJudge`）**，支持优先走 **Android 原生 OkHttp WS**（带 ACK）或 **QQ 手机桥接**，离线/超时自动降级至自托管私有 `ntfy`。 |
| **Android 16 伴侣 App + 统一「保活与更新」中心** | 基于 **Capacitor 8（`compileSdk=36` / `targetSdk=36`）**，适配 Android 16 Edge-to-Edge 安全区与 `remoteMessaging` 前台保活（内置小米/华为/OPPO/vivo/通用 Android 多品牌保活指南，严格零 `dataSync`）；日常前端更新与原生保活体检统一收口至「保活与更新」页面（`/keepalive#app-update`），支持 2 秒免重装 Web OTA 原子热更与 SHA-256 校验，异常自动回滚防变砖。优先按当前启用的 `bundle_id` 检测界面更新，安装包或热更新检查部分失败时单独提示。 |
| **当地真实天气（全镇共享）与地图 WMO 微效** | 设置 →「世界与地图」新增独立的**当地真实天气**卡片：全镇全局生效、不随世界切换，默认**免 Key 接入 Open-Meteo**（IME 安全城市搜索、当前实况与 4 时段体感温度曲线、立即刷新与缓存回退状态），并提供 2A 方案的可折叠**临时覆盖天气**（晴/多云/阴/雾/雨/雪/雷雨 + 温度 + 1 小时 / 3 小时 / 至今日结束，可一键恢复真实天气）；天气自动联动小镇地图微效（按 WMO 数值码决定雨/雪/萤火虫/花瓣，雨夜绝不误放萤火虫）、聊天语境与角色衣橱增减外套；自由穿搭角色按早晚温差静默脱下/原样穿回外套（手动搭配可选择允许天气调节，锁定优先），从家出发时按温度从收藏中挑选外套，避免夏雨天误穿厚衣，普通衣橱角色按真实体感温度与 WMO 评分选衣。 |
| **安全优先与零锁定开源自托管** | 单用户强口令鉴权 + 单 IP 滑窗防爆破限流 + 在线改密、已登录设备管理（同步断开实时 WS）与默认弱口令告警 + `app.secret` 静态加密 API Key 与桥接 Token；SQLite Schema v16 在线一致备份（含 `user-assets`）与 `68MB` Caddy 世界包支持；仓库零硬编码私有域名、私有 IP、真实 QQ 号或个人数据。 |

---

## 系统架构

```mermaid
flowchart TD
  subgraph Clients["客户端与消息接入层"]
    WEB["Web SPA (React 19 / Vite 6 / Tailwind 4)"]
    APP["Android 16 伴侣 App (Capacitor 8 API 36)"]
    OTA["AppUpdater 热更新 (SHA-256 原子切换 / 自动回滚)"]
    FGS["CompanionPushService (remoteMessaging / OkHttp WS)"]
    QQ["手机 QQ (NapCatQQ / OneBot v11 反向 WS)"]
    APP --> OTA
    APP --> FGS
  end

  subgraph Edge["边缘接入层 (可选生产部署)"]
    CADDY_WEB["Caddy 反向代理 (:8411 / flush_interval -1)"]
    CADDY_NTFY["Caddy 私有推送代理 (:8416)"]
  end

  subgraph Backend["FastAPI 单 Worker 核心引擎 (127.0.0.1:8410)"]
    API["REST / SSE / WS 网关 (口令鉴权 + 滑窗防爆破)"]
    QQB["QQ 手机桥接引擎 (单/多小号路由 / 图文语音双向同步)"]
    AIR["多角色读空气与接力导演 (AirCoordinator + TurnOrchestrator + PostTurn)"]
    PROMPT["KV-Cache 提示词拼装 (静态前缀 + 动态尾注 + 世界书)"]
    WORLD["24h 自主生活与小剧场 (15m子时段 / 合餐协调 / 穿衣规整 / 委托小剧场 / 60s履约)"]
    MEM["五层角色隔离记忆 (SQLite FTS5 + jieba + 向量桶 + 过期计划清理)"]
    MEDIA["衣橱换装 / 双轨生图 / 客厅电视发现 / Fish Audio TTS"]
    PUSH["主动推送引擎 (PersonaJudge + 同城守卫 + PushDispatcher)"]
    REL["OTA 发布服务 (web-latest.json / android-latest.json)"]
  end

  subgraph Storage["本地数据主权 (RP_TOWN_DATA_DIR)"]
    DB[("SQLite WAL + FTS5 (rp_town.db / Schema v16)")]
    SEC["主密钥与持久化资产 (app.secret / uploads / map-assets / releases)"]
  end

  subgraph Upstream["外部模型与可选推送 (全部由用户自配)"]
    LLM_MAIN["主力对话模型 (chat_main / OpenAI / Gemini)"]
    LLM_DEC["专用决策模型 (decision_default / SystemOne Jev / Gemini Decisions)"]
    LLM_UTIL["辅助小模型与检索 (utility_default / embedding / rerank)"]
    IMG_TTS["生图与语音服务 (NovelAI / OpenAI Image / MOSS Image / Fish Audio)"]
    NTFY["自托管私有 ntfy (127.0.0.1:8415 / deny-all)"]
  end

  WEB -->|"HTTP / SSE / WS"| CADDY_WEB
  FGS -->|"Bearer WS + ACK"| CADDY_WEB
  OTA -->|"Web Bundle ZIP"| CADDY_WEB
  QQ -->|"OneBot v11 反向 WS + Token"| CADDY_WEB
  CADDY_WEB --> API

  API --> QQB
  API --> AIR
  API --> WORLD
  API --> MEDIA
  API --> REL
  QQB -->|"手机私聊 / 家庭群双向同步"| AIR
  AIR --> PROMPT
  AIR --> MEM
  WORLD --> MEM
  WORLD --> PUSH

  AIR -->|"读空气 / Level 4 消歧 / 后处理门控批处理"| LLM_DEC
  WORLD -->|"委托小剧场 / 偶遇 / 选片门控"| LLM_DEC
  PUSH -->|"Fail-Closed 人设审查"| LLM_DEC
  PROMPT -->|"流式角色回复 (move 标签极速赴约)"| LLM_MAIN
  WORLD -->|"24h 排班 / 记忆提炼 / 幕后剧场"| LLM_UTIL
  MEM -->|"可选向量 / 重排"| LLM_UTIL
  MEDIA --> IMG_TTS
  PUSH -->|"优先 WS 推送 + ACK / QQ 桥接直达"| API
  PUSH -->|"离线或超时降级"| NTFY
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
2. 进入 **「设置 → 模型供应方」** 添加支持 OpenAI Chat / OpenAI Responses / Gemini Native / SystemOne（Jev） / Gemini Decisions / Embedding / Rerank 协议的供应方与 API Key（密钥经本地 `app.secret` 加密落库）；
3. 按下方推荐搭配绑定 `chat_main`、`utility_default` 与可选的专用决策模型 `decision_default`（以及按需细分的 `air_judge_a` / `air_judge_b`）；
4. 进入 **「角色」** 创建或导入角色卡，回到小镇地图即可开启 24 小时多角色生活。

---

## 自定义世界观与地图

默认内置 **「潮汐小镇」**。在应用内 **「设置 → 世界与地图」**，可新建世界、用 AI 建图或导入自定义世界。
详细步骤由程序内引导提示，并可选择多套视觉主题皮肤。
切换世界时，各世界的历史消息、记忆和世界书都会无损保留。
如需用外部 Agent 生成标准地图包，请参阅 [`docs/WORLD_PACK_SPEC.md`](docs/WORLD_PACK_SPEC.md)。

---

## 推荐模型路由搭配

潮汐小镇支持 **14 条独立模型路由**（同一供应方支持多 Key 分组，核心对话、决策与默认小模型均支持主/备双模型自动回退），建议将「主力文笔对话」、「专用结构化决策」与「日常辅助文本」三类分工搭配，既保角色扮演质感，又让多人读空气、接力与后处理门控保持 1~2 秒级低延迟：

| 路由标识 | 用途说明 | 推荐模型类型 | 回落链路与架构说明 |
|---|---|---|---|
| `chat_main` | **主对话模型**（全部角色日常主对话） | 强文笔/强人设旗舰模型（如 Gemini / Claude / GPT / DeepSeek 等主力模型） | **必填**，支持主/备回退与 30 秒首字超时切备，永不静默降级至小模型；配合静态前缀分离最大化 KV-Cache 命中率 |
| `decision_default` | **默认决策模型**（全局专职决策入口） | **专用决策模型**（原生支持 `decision_systemone` SystemOne / Jev / Decider 与 `decision_gemini` Gemini Decisions，亦支持在通用供应商下自动路由 `jev-*` / `decider-*` / `gemini-decision-*` 兼容模型） | **强烈推荐**，0 思考输出（约 1~2 秒），支持主/备回退与页面一键联通测试；统一驱动读空气、Level 4 语义消歧、后处理批处理门控、电视/偶遇/委托小剧场识别及 `PersonaJudge`。**严格隔离，绝不混用普通聊天模型或回落 `utility_default`** |
| `air_judge_a` | **多角色群聊判读 A**（初始发言选人） | 专用决策模型（通常留空即可） | **留空自动继承 `decision_default`**（支持双路竞速 + Hedge 与主/备回退，不参与默认小模型一键套用）；均未配置时退回本地规则 |
| `air_judge_b` | **多角色群聊判读 B**（回复后接力导演） | 专用决策模型（通常留空即可） | **留空自动继承 `decision_default`**（支持主/备回退）；均未配置或切换纯规则时退回 `0ms` 本地规则 |
| `utility_default` | **默认便宜小模型**（辅助文本兜底） | 性价比高的轻量稳定文本模型 | 支持主/备回退；所有未单独配置的辅助文本路由均自动回落至此 |
| `schedule_planner` | **每日日程规划** | 结构化 JSON 稳定的中轻模型 | 生成 24h 日程（含按需 15 分钟子时段、同居合餐协调与每日穿搭）；未配自动回落 `utility_default` |
| `schedule_revisor` | **日程与穿搭动态修订** | 响应较快、JSON 稳定的轻中模型 | 响应对话即时调整日程、提取/修订/取消 `UserPromise` 准点约定与即时换装；未配自动回落 `utility_default` |
| `memory_summarizer` | **长期记忆提炼** | 擅长总结与事实抽取的中轻模型 | 长期记忆批量沉淀与一句话纠偏（不含睡前日记）；未配自动回落 `utility_default` |
| `persona_judge` | **主动消息人设质检** | 理解人设细节的中轻模型（可选兜底） | **已配置 `decision_default` 时优先自动走决策模型**，未配置时回退此文本模型 → `utility_default` |
| `backstage` | **幕后小剧场** | 擅长轻量对白的中轻模型 | 生成离线幕后互动片段（亦作为客厅刷视频文案起草的备选回落）；未配自动回落 `utility_default` |
| `chat_image_prompt` | **生图提示词编写** | 熟悉图像标签的轻模型或主力模型 | 对话内自拍/场景生图提示词编写；未配自动回落 `utility_default` → `chat_main` |
| `chat_assist` | **AI 帮写 / 扩写** | 擅长口语或 RP 润色的轻中或主力模型 | 输入框空白代写与草稿润色（零主聊 KV-Cache 破坏，配合 4 套开箱扩写预设与自定义扩写提示词）；未配自动回落 `utility_default` → `chat_main` |
| `embedding` | **向量嵌入模型** | 专用 `openai_embeddings` 或兼容 Embedding 接口（可选） | 为长期记忆与每日日记生成语义向量；未配置或上游故障自动平滑降级至 SQLite FTS5，零报错 |
| `rerank` | **记忆重排模型** | 专用 `openai_rerank` 或兼容 Rerank 接口（可选） | 对召回候选记忆做相关性精排；未配置或上游故障自动平滑降级 |

> [!TIP]
> **关于专职决策模型（`decision_default`）与多角色发言控制**：
> - **只需配置 `decision_default` 一条即可点亮全镇决策能力**：无需重复填写 `air_judge_a` 与 `air_judge_b`（两者留空会自动继承 `decision_default`）；只有在需要给 A/B 双路分别绑定不同决策供应方做竞速容灾时，才需要单独配置 `air_judge_a` / `air_judge_b`。
> - **零配置亦可平稳运行**：如果你暂时没有接入 SystemOne / Jev 或 Gemini Decisions 决策模型，小镇仍可开箱即用——群聊读空气/接力自动走本地规则，`PersonaJudge` 与其余后处理钩子平滑沿 `utility_default` 文本链路工作；所有决策请求均可在 **「提示词透视 → Decision Inspector」** 中实时查看输入、选项概率分布与延迟。
> - 在 **「设置 → 我的资料与场景 → 多角色发言控制」** 中可随时热调三项参数（无需重启）：
>   - **多人互动深度（`air_max_bot_chain`）**：`关闭 (0)` / `安静 (1 跳)` / `自然 (2 跳 · 默认)` / `热闹 (3 跳)`（API 上限 `4`）；
>   - **允许同伴互相回嘴（`air_allow_banter`）**：默认开启，支持 `A → B → A` 简短回嘴（单人每轮上限 2 次，严禁同人连发）；
>   - **接力裁决模式（`air_followup_mode`）**：`决策模型裁判 (judge · 默认)` 或 `纯规则极速 (rule · 0ms 零额外模型调用)`。

---

## QQ 手机桥接（可选）

潮汐小镇原生内置 **OneBot v11 反向 WebSocket** 服务端（固定路径 `/api/qq-bridge/onebot/ws`），可搭配 **NapCatQQ** 等协议端把小镇的手机私聊、家庭群聊、图文消息、语音条与主动提醒直接同步到你的日常手机 QQ，同时与网页端 / Android 伴侣 App 保持时间线完全互通。

- **双运行模式按需选择**：
  - **单小号多人模式（推荐入门）**：只需维护 **1 个专门 QQ 小号**——既可为每位角色建一个「只有你 + 小号」的专属 2 人小群（零串行、像独立私聊窗），也可直接与小号私聊并用 `/切 <角色名>`、`/列表`、`/状态` 本地快捷指令随时切换，还能另建一个全员家庭群映射至 `phone:group`；共享私聊窗会自动跟随最近发消息的角色并支持长按引用历史消息精准回复原角色，多角色共用时全员强制标注 `【角色名】` 前缀（引用已停用角色亦会礼貌提示不串人）；
  - **多小号独立模式（进阶体验）**：为每位角色绑定独立小号，各自拥有独立好友名片与头像，在家庭群内由本人小号自然接力发言，并支持配置兜底小号防漏消息。
- **3 步快速接入**：
  1. 在网页端进入 **「设置 → QQ 手机桥接」**，打开总开关，点击 **「生成/重置随机 Token」** 并复制保存（AES-256-GCM 加密落库，明文仅展示一次）；
  2. 在 **「主人 QQ 白名单」** 中填入你本人用于聊天的 QQ 号（例如 `<你的QQ号>`；非白名单陌生消息一律丢弃），按需选择单/多小号模式并保存；
  3. 参考 [`deploy/napcat/docker-compose.example.yml`](deploy/napcat/docker-compose.example.yml) 启动 NapCatQQ 并扫码登录 **专用 QQ 小号**，在 NapCat WebUI 添加「Websocket 客户端」，URL 填 `wss://<你的服务器地址>/api/qq-bridge/onebot/ws`（本地同机可用 `ws://host.docker.internal:8410/api/qq-bridge/onebot/ws`），Token 填 `<你的随机AccessToken>`，消息格式选 `array`；回到小镇点击刷新状态与在线测试发送即可。

> [!CAUTION]
> **账号与端口安全红线**：务必使用**专门的 QQ 小号**登录协议端，切勿使用日常主号；NapCat WebUI 端口（`6099`）必须仅绑定回环 `127.0.0.1`（远程管理请走 SSH 本地转发），严禁暴露到公网。完整图文部署与跨机器接入指引请参阅 [`deploy/napcat/README.md`](deploy/napcat/README.md)。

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
│   │   ├── api/                 # REST & WebSocket 路由（auth/chat/map/worlds/schedule/memory/wardrobe/image_gen/tts/tv/backstage/proactive/qq_bridge/app_release 等）
│   │   ├── auth/                # 单人密码认证、滑窗防爆破限流、设备会话管理
│   │   ├── chat/                # 多角色读空气与 Level 4 消歧 (air_coordinator)、后处理决策批处理 (post_turn_decision)、<move> 赴约 (move_tag) 与回合编排 (turn_orchestrator)
│   │   ├── db/                  # SQLite WAL + FTS5 封装、Schema v16 迁移与密钥加密存储
│   │   ├── image_gen/           # NovelAI 原生 / 兼容中转 / OpenAI Image / MOSS Image（星桥自部署）双轨参考图生图服务
│   │   ├── llm/                 # 统一 LLM 客户端、专用决策双协议客户端 (decision_client)、14 路由注册表 (route_registry)、中转兼容层与 Wire Inspector
│   │   ├── memory/              # 五层角色隔离长期记忆分类、日期标签与过期计划清理、FTS5/向量检索与总结
│   │   ├── proactive/           # 主动发言引擎、同城空间守卫、Fail-Closed 人设审查 (persona_judge) 与多通道推送分发器
│   │   ├── prompt/              # KV-Cache 友好静态前缀 / 动态尾注提示词拼装
│   │   ├── qq_bridge/           # OneBot v11 反向 WS 桥接（单/多小号路由、SSRF 安全拉图、语音同步与鉴权）
│   │   ├── realtime/            # WebSocket 连接中心 (WSHub)
│   │   ├── tts/                 # Fish Audio 语音合成、RP 文本过滤与本地 500MB LRU 缓存
│   │   ├── tv/                  # 一起看电视扩展、客厅无登录视频发现与主动分享 (discover)
│   │   ├── world/               # 自主生活调度、15 分钟子时段、同居合餐协调 (household_meal_planner)、60s 准点履约 (promise_service)、用户委托小剧场 (directed_scene_service)、到场偶遇 (encounter_service)、漫游路网、睡眠门禁与衣橱/穿衣规整判定 (wardrobe_neatness)
│   │   └── worldbook/           # 世界书引擎（兼容 SillyTavern JSON）
│   └── tests/                   # 后端自动化与端到端回归测试套件
├── frontend/                    # React + Vite + Tailwind 前端 SPA
│   ├── .env.example             # 前端 API 地址、预设与开发代理模板
│   ├── vite.config.ts           # Vite 构建与本地开发代理配置
│   ├── src/
│   │   ├── pages/               # 小镇地图、聊天室、手机、日程、回忆录、衣橱、画廊、世界书、模型/桥接设置、Prompt & Decision Inspector、保活体检等页面
│   │   ├── components/          # 通用业务、楼层户型视图、定向小剧场、电视分享卡与设置面板组件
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
│   ├── napcat/                  # QQ 手机桥接 NapCatQQ 容器模板与图文接入指南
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
| `RP_TOWN_DRESS_TIDY_SECONDS` | `10.0` | 角色切场景/出门前衣衫轻微不整时的整理耗时（秒；`0` 为关闭，上限保护 `<= 600` 秒） |
| `RP_TOWN_DRESS_CHANGE_SECONDS` | `18.0` | 角色切场景/出门前未着衣或穿睡衣外出时换上应季外出服的耗时（秒；`0` 为关闭，上限保护 `<= 600` 秒） |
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
# 自动读取 backend/app/config.py 中的 APP_VERSION 与 CHANGELOG.md 最新版本摘要（也可用 --app-version / --changelog 覆盖）
bash mobile/scripts/publish_web_bundle.sh
```

脚本会将 `frontend/dist` 确定性打包为 `tide-town-web-*.zip` 并原子写入 `${RP_TOWN_DATA_DIR}/releases/web-latest.json`（含 `app_version`、`changelog`、SHA-256 摘要与 `min_native_version_code` 门槛）。App 启动后自动发现新包、执行 Zip Slip/压缩炸弹防御与 SHA-256 校验，2 秒内原子切换至新版前端；若新包初始化异常，`AppUpdaterPlugin` 会在 WebView 挂载前自动回滚至上一安全版本。

---

## 常见问题排查

<details>
<summary><strong>1. 多人同房/群聊时觉得接力不够热闹，或者太吵了怎么调？</strong></summary>

进入 **「设置 → 我的资料与场景 → 多角色发言控制」** 即可实时调节（无需重启）：
- 想让角色多回嘴接梗：把 **多人互动深度** 设为 `自然 (2 跳)` 或 `热闹 (3 跳)`，并保持 **允许同伴互相回嘴** 开启；
- 想彻底安静或省 token：设为 `关闭 (0)` 或 `安静 (1 跳)`，或把 **接力裁决模式** 切至 `纯规则极速 (0ms)`；
- 接力进行中随时可以直接在输入框打字发送插话，后端会立即中止剩余接力跳数并衔接你的新消息。

</details>

<details>
<summary><strong>2. 专用决策模型（<code>decision_default</code>）必须配置吗？如何排查决策结果？</strong></summary>

- **不是强制项，但强烈推荐**：配置 `decision_default`（支持 `decision_systemone` SystemOne / Jev / Decider 与 `decision_gemini` Gemini Decisions，或在通用供应商下直接选配识别出的兼容决策模型 ID）后，群聊读空气、接力、Level 4 裸名消歧、后处理门控批处理、委托小剧场、电视选片/偶遇与 `PersonaJudge` 都会以 0 思考 1~2 秒高速运行；`air_judge_a` / `air_judge_b` 留空会自动继承 `decision_default`。
- **严格隔离与平滑降级**：决策路由绝不会静默退回普通聊天补全模型；若未配置 `decision_default`，群聊读空气会退回本地规则，其余后处理与人设审查会平滑沿 `utility_default` 文本链路工作。
- 如想查看某次群聊为什么选了某位角色或门控为何放行/拦截，可在 **「提示词透视 → Decision Inspector」** 中查看完整的结构化问题、候选概率分布与耗时日志。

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
<summary><strong>5. 如何管理世界、换底图或导入世界书？</strong></summary>

- 在 **「设置 → 世界与地图」** 管理和切换世界。
- 在「小镇地图」右上角更换底图，手绘底图提示词见 [`docs/NAI_MAP_PROMPTS.md`](docs/NAI_MAP_PROMPTS.md)。
- 「知识库 / 世界书」支持导入和导出 SillyTavern JSON 世界书。

</details>

<details>
<summary><strong>6. QQ 手机桥接该选「单小号」还是「多小号」？会有账号风险吗？</strong></summary>

- **单小号多人模式**维护成本最低，只需 1 个小号即可通过「角色专属 2 人小群 + 全员家庭群」实现接近独立窗口的体验，推荐绝大多数用户优先采用；若希望每个角色在 QQ 上都拥有独立好友资料与群内本人账号，再考虑**多小号独立模式**（需为每个 NapCat 容器隔离端口与持久化目录）。
- 第三方协议端存在平台风控可能，**务必使用专门注册的 QQ 小号**并控制正常聊天频率，切勿登录日常主号；同时务必配置 **主人 QQ 白名单** 并保持 NapCat WebUI 仅监听 `127.0.0.1:6099`。详见 [`deploy/napcat/README.md`](deploy/napcat/README.md)。

</details>

---

## 问题反馈与交流群

遇到使用问题、Bug 反馈或功能建议，欢迎在 GitHub 提交 [Issue](https://github.com/LinYoNv/tide-town/issues)，或直接加入官方反馈交流 QQ 群：

- 群名：**潮汐小镇**
- QQ 群号：**`1138364613`**

<div align="center">

<img src="docs/assets/qq-group-qr.jpg" alt="潮汐小镇 QQ 交流群二维码（群号 1138364613）" width="260" />

</div>

---

## 安全与隐私说明

- **本地数据主权**：全部对话记录、五层长期记忆、世界书、自定义底图、衣橱与生成图片均存储于你掌控的 `RP_TOWN_DATA_DIR`（目录权限 `0700`）。
- **静态加密与最小暴露**：模型供应方、生图与推送 API Key 使用本地主密钥 `app.secret` 加密落库，后端接口绝不回显明文密钥；登录接口内置单 IP 滑动窗口防爆破限流。
- **HTTPS 优先**：推荐通过 Caddy 自动 TLS 或 Tailscale Serve 以 HTTPS 暴露服务并开启 `RP_TOWN_COOKIE_SECURE=1`。
- **防误提交保障**：根目录与 Android `.gitignore` 已默认拦截 `.env`、`.env.local`、`local.properties`、`app.secret`、`*.db`、`*.apk`、`*.keystore`/`*.jks` 及构建产物，提交前请仍使用 `git status` 复核。

---

## 更新日志

完整版本演进（含 `v1.6.2` 最新正式版及历史版本发布说明）请参阅 [`CHANGELOG.md`](CHANGELOG.md)。

---

## 许可协议与使用声明

- 本项目基于 [PolyForm Noncommercial License 1.0.0](LICENSE) 发布：允许个人学习、非商用自托管部署与二次修改，**严禁用于任何商业用途**（包括但不限于直接售卖源码/安装包、商业付费代部署、搭建收费站点/SaaS 或商业套壳分发）。
- 仓库内置的默认地图与房间底图素材（`backend/assets/map-defaults/`）仅限随本项目个人非商用使用，禁止单独提取商用或转售。
- 二次分发或修改本项目时，必须保留完整许可协议与以下必要声明：

```text
Required Notice: Copyright (c) 2026 LinYoNv (https://github.com/LinYoNv/tide-town)
```

- 如需商业使用授权，请在 GitHub 仓库联系作者 `LinYoNv` 另行获取书面授权。
