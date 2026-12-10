# Changelog

All notable changes to **潮汐小镇 · Tide Town** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-12-10

> **首个正式开源发布版（v1.0.0）** —— 带来全新多角色自然接力导演引擎、房间级随时插话打断、跨协议自动关思考安全降级，以及完整的双层小镇生活、五层长期记忆、双轨参考图生图、全链路语音推送与 Android 16 伴侣 App（2 秒 Web OTA 热更新）闭环。

### 核心架构与多角色对话体验

- **多角色读空气 & 接力导演裁判（`AirCoordinator` + `TurnOrchestrator`）**：
  - 将单轮发言限制从 `spoken_ids`（每人硬限 1 次）升级为 `speak_counts` 发言计数预算池，默认开启同伴回嘴（`air_allow_banter=true`），支持 2 人同房 `A → B → A` 自然回嘴拌嘴（单人每轮上限 2 次，严格禁止 `A → A` 同人连发）与 3+ 人房/群聊的多轮接梗（`A → B → C` / `A → B → C → A`）；
  - 路由分工名副其实：`air_judge_a` 专注**初始发言选人裁判**，`air_judge_b` 正式启用为 **1 秒级极简回复后接力导演裁判**（仅输出极短 JSON `{"n":"<char_id|null>","s":"banter|add_on|answer|stop"}`，`max_tokens=32`、`timeout_s=2.5`；未配置时依次回落 `air_judge_a` → `utility_default` → 纯规则）；
  - **0ms 零延迟防卡顿短路**：达到接力跳数上限、无合格候选同伴或回复正文中显式 `@` 未发言同伴时 0ms 直接收尾或直通，避免在末尾空等裁判锁住输入框；
  - **智能裁判 / 纯规则双模式可配**：新增 `air_max_bot_chain`（`0..4`，默认 `2`）、`air_allow_banter`（默认 `true`）与 `air_followup_mode`（`judge` / `rule`，默认 `judge`）三项热配参数，并在前端「设置 → 模型供应方 → 多角色发言控制」提供可视化分段开关；
  - **房间级随时插话打断 & 多气泡独立渲染**：将打断机制统一泛化至当面房间（`in_person`）与手机频道（`phone`），接力或裁判进行中随时可直接打字发送插话，后端毫秒级取消剩余跳数并衔接新消息；确保同一角色同轮二次回嘴渲染为完全独立的气泡，绝不覆盖上一条回复；
  - **手机群聊在线成员感知**：为 `phone:group` 的 `<live_state>` 补齐当前群成员在线与熟睡状态名单注入，同时保持 KV-Cache 静态前缀零改动。
- **跨协议安全降级版自动关思考（`LLMClient`）**：
  - 支持内部极速裁判通过 `disable_thinking=True` 自动注入对应协议的关闭思考参数（OpenAI Responses `reasoning.effort="none"`、OpenAI Chat `reasoning_effort="none"`、Gemini Native `thinkingConfig.thinkingBudget=0`）；
  - 内置上游兼容护栏：当遇到不识别该字段的中转代理（HTTP 400 / 422）时自动剥离字段立即重试，并按 `(provider_id, protocol, model_id)` 写入内存缓存，后续请求零额外重试开销。
- **版本与可观测性对齐**：后端 `APP_VERSION`、`backend/pyproject.toml`、`frontend/package.json` 与 `mobile/package.json` 统一升级至 `1.0.0`；默认启用后端 `app` 命名空间 `INFO` 级结构化日志（兼容 `journalctl` 与 `pytest caplog`）。

### 小镇世界与自主生活系统

- **双层可编辑小镇地图**：
  - **L1 全镇手绘水彩总览地图**：内置清晨 / 午后 / 黄昏 / 深夜四时段天色光影、支持上传自定义总览底图与拖拽微调建筑坐标；
  - **L2 多楼层建筑户型视图**：支持自由新增/重排建筑楼层（含 `1F` / `2F` / 地下室 `B1` 等自定义空间）、上传楼层平面图与单间氛围背景图；
  - **鲜活在场感**：角色头顶实时迷你心声气泡（`mood_whisper`）与跨房间/跨地点路网逐跳步行漫游动画（可调 `RP_TOWN_WALK_SECONDS_PER_HOP`）。
- **24h 自主作息、幕后小剧场与睡眠隔离**：
  - `BackgroundLifeScheduler` 按真实系统时区分钟级推进每日日程、位置移动、穿搭切换与状态更新；
  - 同处一室的角色在用户离线时自发触发轻量**幕后小剧场**（`BackstageService`），晚间自动生成第一人称**每日日记**；
  - **睡眠门禁（`RestGate`）**严格实现当面与手机频道隔离，熟睡时不破坏沉浸感强行秒回，自然醒来后自动补回离线未读手机留言并推送提醒。

### 五层长期记忆、世界书与提示词透视

- **角色硬隔离五层长期记忆**：
  - 全链路按 `character_id` 隔离（SQL、SQLite FTS5、`numpy` 内存向量桶与实体图谱），覆盖 `pinned`（置顶印记）、`atom`（原子事实/偏好/关系）、`episodic`（情节事件）、`self_experience`（角色第一人称小经历）与 `diary`（每日日记）五层结构；
  - 结合 `jieba` 中文分词（显式保留否定词）、SQLite FTS5 与可选 Embedding/Rerank 混合检索（未配置或上游故障平滑降级至 FTS5）；内置防污染门禁、双信号印记判定与一句话记忆整理（支持快照撤销）。
- **世界书与 KV-Cache 友好拼装**：
  - 兼容 SillyTavern 标准 JSON 世界书导入导出与关键词触发插入；
  - 提示词采用「静态前缀 + 动态尾注」分离设计以最大化 Prompt Cache 命中率，并提供 **Prompt Inspector** 与 **Wire Inspector** 实时透视请求结构与原始报文。

### 衣橱换装、双轨生图、语音 TTS 与双通道推送

- **角色衣橱与双轨参考图生图**：
  - 支持维护角色多套服装、对话中赠衣自动入柜与随日程自动换装；
  - 聊天生图（`auto` / `scene` / `selfie`）支持**角色参考图 + 主角形象参考图**双轨联动，兼容 NovelAI 原生（`nai_native`）、NovelAI 兼容中转与 OpenAI Image（`gpt_image`）三类后端，内置 6 套画风预设与可自定义画师槽位。
- **全链路语音合成与高可靠主动推送**：
  - 集成 Fish Audio TTS（`s2.1-pro` / `s2-pro` / `drama-3` / `speech-1.6`），内置可配置 RP 旁白文本正则过滤、英文情绪标签保留及 500MB 本地 LRU 音频缓存；
  - 角色主动联系经 Fail-Closed 人设质检（`PersonaJudge`）把关，优先通过 Android 原生 OkHttp WebSocket 送达并校验 ACK 回执，离线或 20 秒 ACK 超时自动降级至自托管私有 `ntfy`。

### Android 16 伴侣端、2 秒 Web OTA 与开源安全加固

- **Capacitor 8 Android 16（API 36）伴侣 App**：
  - 完整适配 Android 16 强制 Edge-to-Edge 安全区与 `remoteMessaging` 前台保活服务（严格零 `dataSync`，附 `verify_apk_m5_01.sh` 静态合规校验与内置保活体检页）；
  - **2 秒免重装 Web OTA 热更新**：通过 `publish_web_bundle.sh` 原子发布确定性前端 ZIP 与 `web-latest.json`，原生 `AppUpdaterPlugin` 校验 `min_native_version_code`、防御 Zip Slip / 压缩炸弹并核验 SHA-256 后原子切换，启动异常自动回滚防变砖。
- **安全加固与零锁定开源交付**：
  - 单用户强口令鉴权 + 单 IP 滑窗防爆破限流 + `app.secret` 静态加密存储 API Key（接口绝不回显明文密钥）；
  - 零硬编码私有域名、私有 IP 或第三方中转地址：前端地址与快捷预设通过 `frontend/.env.local` 或 App 内动态配置，Android 明文主机白名单通过 `mobile/android/local.properties`（`rp.cleartextHosts`）构建期校验注入；
  - 配套 Ubuntu 一键幂等部署脚本（`deploy.sh --dry-run` / `deploy.sh`）、Caddy 托管块无损合并、私有 `deny-all` `ntfy` 模板与 SQLite 在线备份/恢复脚本。

[1.0.0]: https://github.com/LinYoNv/tide-town/releases/tag/v1.0.0
