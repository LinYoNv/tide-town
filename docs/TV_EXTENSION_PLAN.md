# 潮汐小镇 · 「电视（一起刷视频）」可选扩展正式执行计划（Codex 评审修订版）

> **状态**：已通过 Codex 严格架构评审并补齐全部技术契约 → **第一期立即由蜂群并行实施、全量验收并 2 秒热更新上线**；**第二期（Android APK 原生手机伴刷）待用户实测验收第一期后再启动**。
> **范围**：两期共用同一套后端电视引擎、配置模型、`(world_id, room_id)` 实时伴看协议、STT 适配层与 W1/W2 记忆隔离边界。

---

## 一、产品契约与核心边界（用户已确认）

1. **可选扩展与一级菜单入口**：
   - 在「模型与设置」（`frontend/src/pages/ProvidersSettingsPage.tsx`）新增第 6 个同级一级 Tab：**`tv`（电视）**，与「模型供应商与分配 / 我的资料与场景 / 语音与主动推送 / 生图引擎 / 世界与地图」同级，双向同步 `?tab=tv`。
   - **默认关闭（`enabled: false`）**：关闭时全站零 UI 入口、零后台任务、零网络请求，且 `PromptComposer.build()` 输出与基线逐字节一致。
2. **摆放房间规则（每世界 1 间，自由选择）**：
   - 开启后由用户从当前激活世界的全部房间中任选 **1 个房间** 放置电视（潮汐小镇默认预选 `home_living` 客厅，支持自定义世界/自定义地图；按 `world_id` 独立保存于 `room_id_by_world`）。
   - 所有会话、队列、缓冲与 WS 事件统一以 `(world_id, room_id)` 为键；删房/禁用房间/切世界时立即清理关联电视会话与后台任务，设置页给出清晰提醒并允许重选。
   - **不新增重复的“喊她一起看”按钮**：用户直接使用现有「约她一起」即可。
3. **居民进入电视房间的环境感知（严格保静态前缀稳定 + 有界预算）**：
   - 仅注入 `PromptComposer` 的 `dynamic_tail`（`<live_state>` 槽位），**严禁写入 `static_prefix`**，确保静态前缀逐字节不变。
   - **严格预算控制（≤ 320 字符）**：`<live_state>` 默认上限为 1500 字符，电视片段强制压缩在 ≤ 320 字符内（仅注入片名、播放状态、1–2 条 `t <= current_time` 的凝练画面/时间线/弹幕高能摘要与 1 行第三方视频边界提示），**绝不塞原始字幕或原始弹幕**。
   - 当电视扩展开启且角色身处本世界电视房间：
     - 电视关闭时：自然告知角色「当前房间设有一台电视（目前关着），如果对方提议，你们可以在这里一起看视频」。
     - 电视开启时：注入当前观看摘要（仅 `t <= current_time` 防剧透）及第三方视频认知边界。
4. **第一期片源三合一 + PC 同屏伴刷（降级状态作为正式契约）**：
   - 每个加载项均显式返回正式枚举状态：
     - `playback_mode`：`proxy_video | direct_video | local_blob | bilibili_iframe | screen_share | metadata_only`
     - `understanding_level`：`vision_and_text | vision_live | text_only | metadata_only | unavailable`
     - `degradation_reason`：人类可读的中文降级原因（如 B 站无可用单流已降级内嵌播放、外链 CORS 限制无法前端截帧、抖音触发风控仅保留元信息等），透明展示在播放器状态胶囊中。
   - **B 站链接**（`BV` / `av` / `b23.tv` / `bili2233.cn`）：100% 纯 HTTP（WBI 签名 + 无登录 `buvid3/4` SPI + `trust_env=False` + CDN 零 Cookie 隔离 + 接口分组渐进熔断 + AI 字幕 `aid+cid` & 2-gram 防串片校验 + 弹幕 30s 峰值窗与聚类提纯 + 恰饭广告剥离 + 防 SSRF 封面代理 + 低码率 H.264 Range 流代理，取流失败自动降级 `bilibili_iframe` 官方内嵌播放）。
   - **本地视频 / 直链 MP4/WebM**：浏览器 `URL.createObjectURL(file)` 零上传秒播（绕过 Caddy 20MB 限制、零服务端磁盘与带宽占用），支持外挂 `.srt`/`.vtt` 字幕 + 前端 `<canvas>` 2×2 时间戳拼图/单帧抽帧（自动捕获外链 CORS tainted canvas 并诚实降级为无前端截帧）。
   - **抖音链接**（`v.douyin.com` / `douyin.com/video|note|slides`）：纯 HTTP 无 Cookie 快路径（Mobile Safari UA / `_ROUTER_DATA`），**零无头浏览器**；遇反爬/风控显式降级并诚实提示。
   - **PC 浏览器端同屏伴刷（`getDisplayMedia`）**：运行时探测 `typeof navigator?.mediaDevices?.getDisplayMedia === 'function'`——**在不支持的 Android Capacitor WebView 上自动隐藏该入口**（附轻量提示“手机端原生伴刷将于二期 APK 提供”）；桌面端支持一键共享 B 站/抖音标签页，前端低频变化检测抽帧（划走防抖 + 静止跳过）+ 可选标签页音频分片上传至统一的 `/api/tv/live/*` 协议。
5. **成本优化、并发取消、多人伴看与 W1/W2 记忆硬隔离**：
   - **成本控制**：同一视频/画面变化仅做 **1 次共享 VLM 理解**（视觉部分 $O(1)$，多角色文本回复为 $O(N)$）。默认 `attach_live_frame_to_chat: false`，所有同房角色共享轻量文字 digest；即使用户主动开启 `attach_live_frame_to_chat`，每轮也**仅给首位发言角色附带 1 张瞬时帧**，避免 $N\times$ 重复视觉计费，且绝不持久化至 `timeline_messages` 或 `uploads/`。
   - **并发取消零死锁**：VLM 理解、HTTP 解析与 STT 调用全程**绝不持有** `TurnOrchestrator._get_room_lock`；自动伴看注册独立 `tv_cancel_event` 并接入房内运行生命周期，`notify_user_activity(world_id, room_id)` 仅置位 `cancel_event`（不获取房锁，杜绝非可重入锁互锁），用户发消息立即中止任何排队或运行中的自动伴看。
   - **非用户触发上下文**：向 `AirCoordinator.decide_speakers()` 传入显式 `trigger_context`（如 `[电视伴看] 正在一起看《...》当前画面...`），避免把旧用户消息误判为当前电视讨论触发语；熟睡角色严格隔离。
   - **可持久化的 W1/W2 记忆来源标记（Schema v12 `tv_message_tags`）**：
     - 通过无损幂等迁移 `SCHEMA_VERSION = 12` 新增关联表 `tv_message_tags (message_id PRIMARY KEY REFERENCES timeline_messages(id) ON DELETE CASCADE, world_id, room_id, tv_title, source_kind, created_at)`，零修改 `timeline_messages` 既有列结构。
     - 伴看回复及电视播放期间同房用户消息写入 `tv_message_tags`；`MemorySummarizer` 通过 `LEFT JOIN tv_message_tags` 在对话记录标注 `[一起看电视 · 第三方视频《...》]`，并结合系统提示词铁律 + 后置摘要校验（`_guard_tv_memory_facts`），杜绝把第三方视频剧情沉淀为角色或用户的亲身经历。

---

## 二、安全与协议硬契约（Codex 评审逐项加固）

1. **SSRF 抗 DNS Rebinding + 受控 Range 代理（`backend/app/tv/safety.py`）**：
   - 自定义解析与固定 IP 连接校验（`PinnedIpTransport` / 解析阶段校验所有 A/AAAA 记录均为公网地址，拒绝 IPv4/IPv6 回环、私网、链路本地 `169.254.0.0/16`/`fe80::/10`、CGNAT `100.64.0.0/10`、保留/多播段，并在实际连接时锁定已校验公网 IP + 正确 SNI/`Host`，逐跳复验重定向且限制最多 4 跳）。
   - 流代理严格限定受信任媒体 CDN 白名单与协议（仅 `http`/`https`）、上限 2 路并发流、转发 `Range` 并校验上游 `206 Partial Content` + `Content-Range` + `Accept-Ranges: bytes`、强制响应流超时与字节上限，绝不向 CDN 转发用户 Cookie/`SESSDATA`。
2. **短时效单资源签名能力令牌（不泄露主会话 Token）**：
   - `/api/tv/cover/{media_token}` 与 `/api/tv/stream/{media_token}` 采用 **HMAC-SHA256 签发的短时效（≤30 分钟）单资源能力令牌**（绑定 `resource_kind`、`resource_key`、`exp` 并由内存注册表校验），在 `<img src>` / `<video src>` 中**绝不暴露用户主会话 Token**，同时天然兼容桌面浏览器、移动端浏览器与 Android Capacitor WebView，且所有写接口仍强制 `require_auth`（拒绝 query token）。
3. **`LLMClient` 显式路由覆写 + 独立 STT 适配层**：
   - 在 `backend/app/llm/client.py` 新增 `resolve_explicit_route(provider_id, provider_key_id, model_id, purpose="utility_default")` 并在 `stream_chat()` / `complete()` 支持可选 `route_override: ResolvedRoute | None = None`（严格校验供应商已启用、协议属于 `openai_chat | openai_responses | gemini_native`，复用 `resolve_provider_key(..., strict=True)` 与 `WireInspector` 全量脱敏 trace）。
   - 未显式配置视觉模型时，`TvDigestEngine` 显式按 `schedule_revisor（若已配置） → utility_default → chat_main` 回退解析。
   - 新增独立 `backend/app/tv/stt.py`（`SttAdapter`）：支持 OpenAI 兼容 `POST {base_url}/audio/transcriptions` multipart 上传与 Gemini Native `inline_data` 音频转写；校验 MIME/大小（≤2MB），未配置或上游不支持时显式返回 `{"status": "unavailable", "reason": ...}`（绝不静默丢弃）。

---

## 三、模块与文件划分（Wave 0 冻结契约 → Wave 1 四路并行 → Wave 2 两路并行）

### Wave 0（主代理先行落盘冻结契约，零歧义）
- `backend/app/tv/__init__.py`
- `backend/app/tv/models.py`（冻结全部 Pydantic/dataclass 契约：`TvConfig`、`PlaybackMode`、`UnderstandingLevel`、`TvMediaItem`、`VideoDigest`、`TvRoomSession`、全部 REST 请求/响应模型、`tv.state_updated` WS payload）
- `frontend/src/lib/tvTypes.ts`（与后端严格对齐的 TypeScript 类型）

### Wave 1（4 个蜂群工人全并行，文件严格互斥）
1. **`tv-core-providers`**：
   - 新建 `backend/app/tv/safety.py`、`backend/app/tv/text_filters.py`、`backend/app/tv/providers.py`
   - 单元测试 `backend/tests/test_tv_providers_and_filters.py`（含具体 IPv4/IPv6/链路本地/混合 DNS/私网重定向 SSRF 反例、弹幕 30s 峰值与聚类、广告剥离、B 站 AI 字幕串片校验、抖音无 Cookie 降级、Range 206 校验）
2. **`tv-digest-service`**：
   - 新建 `backend/app/tv/stt.py`、`backend/app/tv/digest.py`、`backend/app/tv/service.py`、`backend/app/api/tv.py`
   - 单元测试 `backend/tests/test_tv_service.py`（`(world_id, room_id)` 会话隔离、删房/切世界清理、防剧透 `t <= current_time`、≤320 字符 `<live_state>` 预算、短时效签名媒体令牌正反向、STT unavailable 显式返回、自动伴看冷却与用户活动即时取消）
3. **`tv-frontend-settings`**：
   - 新建 `frontend/src/api/tv.ts`、`frontend/src/components/settings/TvSettingsPanel.tsx`
   - 精准修改 `frontend/src/pages/ProvidersSettingsPage.tsx`（新增 `tv` Tab + `?tab=tv`）、`frontend/src/components/PlaceRoomsView.tsx`（电视房卡片小徽标）
4. **`tv-frontend-capture`**：
   - 新建 `frontend/src/lib/tvCapture.ts`、`frontend/src/lib/tvCapture.test.ts`、`frontend/src/components/chat/TvPlayerPanel.tsx`
   - 遵循 **Modern Web Guidance（`responsive-design`）**：视频区 `aspect-ratio: 16/9` 零 CLS、动态视口单位 `dvh`、运行时探测 `getDisplayMedia`（WebView 自动隐藏共享标签页）、CORS canvas 污染安全降级、明确展示 `playback_mode` / `understanding_level` / `degradation_reason` 胶囊

### Wave 2（2 个蜂群工人并行集成，文件严格互斥）
1. **`tv-backend-wiring`**：
   - 精准接线：`backend/app/config.py`（`tv_cache_dir`）、`backend/app/db/migrations.py`（`SCHEMA_VERSION = 12` + `_migrate_v11_to_v12` 建 `tv_message_tags`）、`backend/app/llm/client.py`（`resolve_explicit_route` + `route_override`）、`backend/app/runtime.py`、`backend/app/main.py`、`backend/app/world/map_service.py`（删房/禁用清理钩子）、`backend/app/world/world_service.py`（切世界清理钩子）、`backend/app/prompt/composer.py`（`<live_state>` 注入 + `ephemeral_images` 瞬时帧）、`backend/app/chat/turn_orchestrator.py`（用户发话即时取消自动伴看 + `run_tv_companion_turn` + `tv_message_tags` 写入 + 仅首位附帧）、`backend/app/chat/air_coordinator.py`（显式 `trigger_context`）、`backend/app/memory/summarizer.py`（`LEFT JOIN tv_message_tags` + 第三方视频记忆护栏）
   - 集成测试：`backend/tests/test_tv_integration.py`
2. **`tv-chatroom-wiring`**：
   - 精准接线 `frontend/src/pages/ChatRoomPage.tsx`（仅电视房显示电视开关、订阅 `tv.state_updated`、桌面左右分栏 & 移动吸顶可折叠面板、发送消息附带同步进度）

---

## 四、第一期主代理验收与上线标准

1. 全量后端 `pytest` 全绿 + 全量前端 `tsc --noEmit --noUnusedLocals --noUnusedParameters`、`node --experimental-strip-types --test`、`vite build` 全绿。
2. 生产部署前先跑 `deploy/scripts/backup.sh` 备份且 `integrity_check=ok` → 同步并重启后端 → 发布 2 秒 Web OTA。
3. 真 Chrome Playwright 在 `1440×900` & `390×844` 双端实测：设置页保存持久化、电视房/非电视房入口隔离、桌面左右分栏与移动吸顶零溢出、真实公开 B 站链接解析与本地视频播放抽帧、点击「看这幕」实时收到流式伴看回复、0 console error / 0 HTTP >= 400。
4. 零敏感门禁扫全仓库 clean → `git commit & push origin main`。
5. **第一期上线后立即暂停并交付给用户实测验收；待用户确认一期满意后再启动第二期 APK 开发。**

---

## 五、第二期蓝图：Android APK 原生「手机伴刷模式」（一期验收后启动）

> 补齐 Codex 评审指出的全部 Android 16 (API 36) 合规前置条件，复用第一期 `/api/tv/live/frame`、`/api/tv/live/audio`、`/api/tv/react` 与 `CompanionPushService` 的 WS 通道。

1. **Android 16 清单与权限声明（`AndroidManifest.xml`）**：
   - 新增权限：`FOREGROUND_SERVICE_MEDIA_PROJECTION`、`PACKAGE_USAGE_STATS`、`SYSTEM_ALERT_WINDOW`、可选 `RECORD_AUDIO`（仅在用户开启内录音频时动态申请）；
   - 新增独立前台服务 `<service android:name=".TvScreenWatchService" android:exported="false" android:foregroundServiceType="mediaProjection" />`（**严禁**从 `BOOT_COMPLETED` 启动，仅由用户在前台主动授权 `MediaProjection` 后启动；若开启内录音频则按 API 34+ 要求声明对应前台服务类型组合）。
2. **原生屏幕采样 `TvScreenWatchService.kt`**：
   - `MediaProjection` + `VirtualDisplay` + `ImageReader` 3–5s 低频采样（540px JPEG ~25KB）+ 本地 32×32 灰度 MAD 静止跳过 + 划走防抖（3–5s）；
   - `UsageStatsManager` 前台包名白名单（默认抖音 `com.ss.android.ugc.aweme`、B 站 `tv.danmaku.bili`、小红书 `com.xingin.xhs`），切微信/支付宝/桌面/锁屏毫秒级暂停；状态栏常驻一键「暂停 / 恢复 / 关电视」。
3. **2-1：悬浮吐槽气泡 + 迷你控制浮球**：
   - 消费 `CompanionPushService` WS 电视伴看消息，在视频画面角落弹出半透明角色头像+吐槽气泡（5–6s 淡出）；
   - 迷你浮球支持快捷回一句、点「看这幕」、暂停、关电视；无悬浮窗权限时无缝退化系统横幅通知 + 可选 TTS 语音伴听。
4. **2-2：可选系统内录音频 + STT（`AudioPlaybackCapture`）**：
   - 默认关闭；需同时具备投屏授权与 `RECORD_AUDIO` 权限，16kHz 单声道 10–15s 分片（静音门限跳过）上传 `/api/tv/live/audio`；
   - 来源 App 若禁止内录（`ALLOW_CAPTURE_BY_NONE`）或服务端未配置 STT，自动显式提示并优雅退回纯画面模式。
5. **发布**：升级 `versionCode` 至 `15`（`v0.7.0`），构建签名 Release APK 并发布至应用内更新接口 + 真机 WebView/投屏 E2E 验证。
