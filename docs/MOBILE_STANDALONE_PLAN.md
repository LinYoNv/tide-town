# 潮汐小镇（Tide Town）纯移动端单机版（Android 16）权威执行计划

> **当前状态**：**暂缓实施（2026-12-13）** — 已完成架构拍板与 Phase 0 Chaquopy 实测 POC，后续需要启动时直接从 Phase 1 接续。
> **维护纪律（必读）**：本文件是纯移动端单机版项目的**唯一权威执行方案与决策账本**。重启推进本项目时，**必须先完整通读本文件再动手**；任何方案变更、踩坑结论、实测指标或阶段完成状态都必须第一时间回填本文件并更新文末「变更账本」。

---

## 1. 已拍板的核心产品与架构决策

| 决策项 | 最终结论 | 备注 / 拒绝的替代方案 |
|---|---|---|
| **目标平台** | **仅 Android（`arm64-v8a`，Android 16 / API 36，`minSdk=24`）** | 明确不做 iOS；避免为 iOS 重写 9.2 万行后端 |
| **技术路线** | **路线 A：Capacitor 8 + Chaquopy 17.2.0 内嵌现有 Python FastAPI 后端** | 零重写复用 92,211 行后端与 921 项测试；与服务端永久同源；拒绝路线 B/C（TS/Rust 重写双代码库）与路线 D（`nodejs-mobile` 无法过 16 KB 对齐 / Termux 门槛过高） |
| **运行模式** | **双模一体 App：「手机单机模式（免服务器）」+「连接远程自托管服务器」** | 远程模式原有 `CompanionPushService` 推送保活与 2 秒 Web OTA 100% 保留不退化 |
| **单机后台调度** | **强制统一：「WorkManager 每 15–30 分钟省电唤醒 + 切回前台离线补算引擎」** | **不做**单机模式常驻保活开关（省电、抗 LMK 杀进程、行为统一）；单机推送直走 Android 原生 `NotificationManager`，无需 `ntfy` 与远程 WS 长连接 |
| **向量加速依赖** | **单机版默认不打包 `numpy`**（内置 20 行纯 Python `array('f')` 余弦计算替代） | 节省 ~15–20 MB 包体并减少 native `.so` 风险，FTS5 + 语义检索照常可用 |
| **内置底图优化** | **单机 APK 内置默认底图构建期转 WebP（q=85）** | 将 `backend/assets/map-defaults` 从 25.74 MB 压至 ~6–8 MB（原 PNG 仓库不动） |

---

## 2. Phase 0 独立沙盒 POC 实测结论（2026-12-12 · Linux 构建机实测）

已在 Ubuntu 构建环境（OpenJDK 21 + Android SDK 36 + Gradle 8.14.3 + AGP 8.13.0 + Kotlin 2.1.20）通过完全隔离的沙盒工程完成首次真实 Chaquopy 构建验证：

| 验证项 | 实测结果 | 工程结论 |
|---|---|---|
| **Chaquopy 版本 & 兼容性** | `com.chaquo.python:17.2.0` + Python `3.12` + AGP `8.13.0` + API `36` | **一次编译通过（BUILD SUCCESSFUL）**，与现有 `mobile/android` 工具链完全匹配 |
| **核心运行时 16 KB 页对齐** | `lib/arm64-v8a/` 全部 **9/9 `.so`**（含 `libpython3.12.so`、`libsqlite3_python.so`、`libcrypto_python.so`、`libssl_python.so`）`LOAD p_align = 0x4000` | **100% 满足 Android 15/16 16 KB 页对齐硬红线** |
| **SQLite FTS5 支持** | `libsqlite3_python.so`（1.22 MB）实检包含 `fts5` / `fts5_get_locale()` / `fts5vocab` 符号 | **原生开箱支持 FTS5**，五层长期记忆零改造 |
| **实测包体（arm64-v8a）** | 含 `starlette`、`uvicorn`、`aiosqlite`、`httpx[socks]`、`jieba`、`cryptography`、`python-multipart`、`pillow` 的完整调试 APK = **46 MB**（`47,281,392 B`） | 叠加 Capacitor 壳（5.2 MB）+ `pydantic-core`（~2 MB）+ WebP 底图（~7 MB）≈ **60 MB**，体量健康 |
| **发现的 3 个硬细节（Phase 1 必解）** | ① `pydantic-core` 在 Chaquopy 官方索引与 PyPI 均无 Android wheel；<br>② `jieba==0.42.1` 仅发布 `.tar.gz`，Chaquopy 17 默认 `--only-binary` 会拒绝；<br>③ 需实检 `assets/chaquopy/requirements-arm64-v8a.imy` 内第三方 `.so`（`cryptography`/`cffi`/`pillow`）的 16 KB 对齐情况 | ① 用 NDK r28 + Rust/`maturin` 一次性交叉编译 16 KB 对齐的 `pydantic_core-*-cp312-cp312-android_24_arm64_v8a.whl`；<br>② 构建脚本自动将 `jieba` 预打包为 `py3-none-any.whl`；<br>③ 若 `.imy` 内有 4 KB `.so`，按需重编或用 Android Keystore 替代 `cryptography` |

---

## 3. 目标系统架构（双模一体 · 同源单库）

```text
┌────────────────────────────────────────────────────────────────────┐
│  React 19 SPA (frontend/dist) 运行于 Capacitor 8 Android WebView   │
│  ├── 启动模式选择：单机本地模式 ↔ 远程自托管模式（可随时切换）       │
│  └── 单机模式请求 http://127.0.0.1:<port>/api/* + X-Local-Token    │
└───────────────┬────────────────────────────────┬───────────────────┘
                │ (单机模式)                      │ (远程模式 · 保持不变)
                ▼                                ▼
┌────────────────────────────────────┐  ┌────────────────────────────┐
│  LocalBackendPlugin (Kotlin)       │  │ CompanionPushService (FGS) │
│  ├── 托管 Chaquopy CPython 3.12    │  │ OkHttp WS → 远程自托管后端  │
│  ├── 绑定 127.0.0.1 动态空闲端口    │  └────────────────────────────┘
│  ├── 启动随机 256-bit X-Local-Token │
│  ├── 注入 NativeNotifyBridge 回调  │
│  └── 切回前台触发 /internal/catchup │
├────────────────────────────────────┤
│  Embedded FastAPI (backend/app/)   │
│  ├── RP_TOWN_EMBEDDED_MOBILE=1     │
│  ├── 数据目录：filesDir/rp-town-data│
│  ├── 外部模型/生图/TTS 直连 HTTPS   │
│  └── 本地事件直推 Android 通知栏    │
├────────────────────────────────────┤
│  StandaloneLifeWorker (WorkManager)│
│  ├── PeriodicWork 15~30min (有网)  │
│  ├── 唤醒 Python 执行 run_tick_once │
│  ├── 本地弹通知（醒来/主动/剧场/日记）│
│  └── 执行完毕释放，不常驻耗电       │
└────────────────────────────────────┘
```

---

## 4. 关键技术规范与安全红线（不可违背）

### 4.1 本地回环端口安全（防止同机其他 App 偷数据）
- 严禁在 `RP_TOWN_EMBEDDED_MOBILE=1` 下简单关闭鉴权！
- 每次进程启动由 Kotlin `SecureRandom` 生成 32 字节 base64url 随机令牌 `RP_TOWN_LOCAL_BRIDGE_TOKEN`，注入 Python 进程环境变量，并通过 Capacitor Bridge 仅返回给本 App WebView 内存（不落明文文件、不打印日志）。
- 后端在单机模式下：
  - 仅监听 `127.0.0.1:<动态端口>`；
  - 所有 `/api/*` 请求（除 `/api/health`）必须校验 `X-Local-Token`（或 `Authorization: Bearer <local_token>` / 媒体 URL `?token=<local_token>`），免去用户输入登录密码的同时，彻底阻断手机上其他恶意 App 扫描本地端口读取聊天记录、日记或 API Key；
  - CORS 仅放行 Capacitor 本地 Origin（`https://localhost` / `http://localhost` / `capacitor://localhost`）。

### 4.2 强制后台策略：WorkManager + 切前台离线补算（无常驻保活开关）
- **后端单机模式开关（`RP_TOWN_EMBEDDED_MOBILE=1`）**：
  - 前台存活期间：按正常 60 秒 `minute_sync` 推进当前时段与步行；
  - 切入后台（`Activity.onStop()`）：通知本地后端暂停 60 秒轮询循环（节省电量，防 Doze 唤醒抖动），交由 `WorkManager` 接管；
  - **WorkManager 周期任务（`StandaloneLifeWorker`）**：
    - `PeriodicWorkRequest` 间隔 **15 分钟**（Android 允许的最小周期，实际受 Doze 调度在 15–30 分钟窗口执行），约束 `NetworkType.CONNECTED` + `RequiresBatteryNotLow(true)`；
    - 唤醒后确保 Chaquopy 已启动，直接进程内调用 `mobile_bridge.run_background_tick()`（**无需启动整套 Uvicorn HTTP 监听**即可跑排班/主动消息/小剧场/日记，更省内存更快！若本地服务已在跑则共用同一 SQLite WAL 连接并走文件/线程锁防并发）；
    - 有推送事件（主动消息、醒来、幕后小剧场、今日日记）时，通过 Chaquopy 回调 Kotlin `LocalNotificationBridge.post(...)` 直接发到系统通知栏（复用现有 `channel_chat` 与 `channel_town_events` 渠道及深链 `/phone/{charId}`、`/schedule?tab=backstage`、`/schedule?tab=diary`），**零 `ntfy` 依赖**。
  - **切回前台「离线补算引擎（Catch-Up Simulation）」**：
    - `Activity.onStart()` 恢复前台后，若距离上次 `last_synced_at` 超过 2 分钟，立即执行 `run_catchup_sync(now)`：
      1. 纯 SQLite 批量将已过去时段的未完成槽位推进至 `completed`（绝不伪造 `execution_receipt`）；
      2. 同步当前时间点所有角色的房间位置、活动与睡眠状态；
      3. 若跨过起床时刻且存在未读手机留言，触发醒来补回；
      4. 若错过昨日睡前日记且尚未生成，异步补写昨日日记（复用已有次日补写机制）；
      5. 全程纯本地 DB 同步控制在 `< 500ms`，前端无卡顿白屏。

### 4.3 数据主权、存储安全与一键整机迁移
- **数据落盘**：严格落在 `context.filesDir/rp-town-data/`（Android 应用私有目录，不被 WebView 清理缓存误删，也不暴露给外部存储）。
- **一键备份与跨端互迁**：
  - 复用 `deploy/scripts/backup.sh` 同款 SQLite 在线 `Connection.backup()` + `PRAGMA integrity_check` 逻辑，新增后端接口 `POST /api/system/backup/export`（流式下载含 `rp_town.db` + `app.secret` + 媒体目录 + SHA-256 清单的 ZIP）与 `POST /api/system/backup/import`（校验签名/防 Zip Slip/完整性后原子替换并重载容器）；
  - 通过 Android SAF（`ACTION_CREATE_DOCUMENT` / `ACTION_OPEN_DOCUMENT`）让用户一键存到手机「下载/网盘」或直接导入自托管 VPS 备份包，实现 **手机单机 ↔ 自托管服务器 无损双向迁移**。
- **Android 16 合规红线（延续 M5-01）**：
  - 严禁任何 `FOREGROUND_SERVICE_DATA_SYNC` / `dataSync`；
  - 全部 `.so`（含 `lib/` 与 `.imy` 内解压 `.so`）必须通过 16 KB 页对齐检查（`LOAD p_align >= 0x4000`）；
  - 默认 `network_security_config.xml` 仅放行 `127.0.0.1` 与 `localhost`（单机模式零明文外网例外）。

---

## 5. 分阶段实施路线与硬验收判据

### Phase 1：Wheel 工具链打通与真机最小启动验证（1–2 天）
- [ ] 在构建机实检 `assets/chaquopy/requirements-arm64-v8a.imy` 内 `cryptography`/`cffi`/`pillow` 所有 `.so` 的 16 KB 对齐；若有 4 KB `.so`，确定升级/替换策略（如 `cryptography` 可在单机模式无缝切 Android Keystore AES-GCM 或重编）。
- [ ] 用 Android NDK r28 + Rust + `maturin` 交叉编译 16 KB 对齐的 `pydantic_core-*-cp312-cp312-android_24_arm64_v8a.whl`（写出可复现脚本 `mobile/scripts/build_android_wheels.sh`），并生成 `jieba` 纯 Python wheel。
- [ ] 在 `backend/app/memory/retriever.py` 为无 `numpy` 环境补充 20 行纯 Python `array('f')` 余弦相似度实现，使单机版不依赖 `numpy` 也能完整跑通向量检索。
- [ ] 最小真机验证 APK：将完整 `backend/app/` 打进独立构建 flavor（`standalone`），验证冷启动在真机 Android 16 上成功拉起 `create_app()`、通过 `/api/health`、执行一次真实 FTS5 写入与查询、验证零 16 KB 崩溃日志。
- **硬判据**：① 全部 `.so`（`lib/` + `.imy`）16 KB 校验 0 失败；② 真机启动时间 `< 4s`；③ `GET http://127.0.0.1:<port>/api/health` 返回 `{"status":"ok","db":"ok"}`；④ 现有服务端 pytest 921+ 项 0 回归。

### Phase 2：双模 App 架构、本地安全桥接与底图轻量化（2–3 天）
- [ ] **Gradle 双 Flavor 隔离**：`remote`（现有 ~5.2 MB 薄壳，保持 100% 兼容）与 `standalone`（内嵌 Python 双模版，约 55–65 MB）。
- [ ] **后端单机模式适配**（`RP_TOWN_EMBEDDED_MOBILE=1`）：
  - `auth/deps.py` 支持 `X-Local-Token` 本地令牌校验与免密自动会话；
  - `main.py` 暴露可控生命周期钩子（暂停/恢复 60s 轮询、`run_catchup_sync`、注入本地通知回调）；
  - `mobile/scripts/prepare_embedded_backend.sh` 同步精简后端代码 + 将内置 `map-defaults` 转 WebP（目标总包体 `<= 65 MB`）。
- [ ] **Kotlin 原生桥接**：`LocalBackendService` / `LocalBackendPlugin` 管理动态空闲端口、随机 `X-Local-Token`、Python 服务启动/就绪事件、本地通知回调。
- [ ] **前端双模入口**：首次启动页提供「手机单机模式（免服务器）」与「连接自托管服务器」清晰二选一，设置页支持随时切换模式；单机模式下自动隐藏无意义的远程登录门、ntfy 配置与远程保活体检卡。
- **硬判据**：① 无服务器纯离线环境完成「首次建角色 → 地图漫游 → 聊天流式回复 → 写入五层记忆 → 切页重启数据不丢」端到端闭环；② 无 `X-Local-Token` 请求 `127.0.0.1:<port>/api/characters` 严格返回 `401`；③ 远程模式切换回原服务器 100% 正常工作。

### Phase 3：强制 WorkManager 后台调度与离线补算引擎（2 天）
- [ ] 实现 Kotlin `StandaloneLifeWorker`（`PeriodicWorkRequest` 15 min，有网且非低电量，调 Chaquopy `run_background_tick()`），与前台 Uvicorn 共用互斥锁防 SQLite 锁竞争。
- [ ] 补齐 `mobile_bridge.py` 本地通知分发：主动消息、角色醒来、幕后小剧场、今日日记直推 Android `channel_chat` / `channel_town_events`，点击直达对应私聊或 `/schedule?tab=backstage|diary`；遵守免打扰时段与休息静默。
- [ ] 实现并单测 `run_catchup_sync(now)`（模拟中断 6 小时恢复前台：已过时段推进为 `completed`、位置与睡眠状态同步、跨起床触发醒来补回、昨日缺日记触发补写）。
- **硬判据**：① `adb shell cmd jobscheduler run` / WorkManager 强制触发实测后台弹出角色消息/小剧场系统通知并点击直达；② 连续 24 小时待机耗电正常、无 ANR/Crash；③ 离线补算单元测试覆盖 0m / 30m / 6h / 跨日 4 种场景全绿。

### Phase 4：一键整机备份迁移、合规校验与灰度发布（1–2 天）
- [ ] 实现整机 ZIP 导出/导入接口（在线 SQLite `backup()` + 媒体目录 + SHA-256 校验 + 防 Zip Slip）与前端「设置 → 本地数据备份与迁移」UI（兼容 Android SAF 保存/选取文件）。
- [ ] 升级 `verify_apk_m5_01.sh` 增加 **16 KB ELF 对齐门禁**（扫描 APK 内 `lib/` 与 `.imy` 全部 `.so`）与体积监控。
- [ ] 真机完整验收（Android 16 实体机：冷启动、聊天、生图、TTS、世界切换、后台 WorkManager 推送、整机备份恢复）后发独立 Release 产物 `tide-town-standalone-v*.apk`。

---

## 6. 变更账本（Decision & Progress Log）

- **2026-12-12（v1.0 立项 + Phase 0 POC 完成）**：
  - 用户拍板：① 不做 iOS，走 Android 16 Chaquopy 内嵌现有 Python 后端双模路线；② 单机后台强制采用「WorkManager 15–30 分钟省电唤醒 + 切前台秒补算」（不提供常驻保活开关）；③ 先跑最小 POC 验证。
  - 完成独立沙盒 Chaquopy `17.2.0` + Python `3.12` 构建实测：APK `46 MB`（`47,281,392 B`）、9/9 核心 `.so` 全通过 `0x4000` 16 KB 对齐、`libsqlite3_python.so` 实证内置 FTS5；锁定 Phase 1 待解项为 `pydantic-core` 交叉编译轮子、`jieba` 纯 Python 预打包、以及 `.imy` 内第三方 `.so` 16 KB 复核。
- **2026-12-13（暂缓实施）**：
  - 用户确认纯移动端单机版暂缓推进，方案文档留档备查，需要时直接按 Phase 1 启动。
