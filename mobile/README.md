# 潮汐小镇 · Tide Town Mobile（v1.0.0）— Capacitor 8 Android 16 (API 36) 原生伴侣工程

本目录承载「潮汐小镇 · Tide Town」`v1.0.0` Android 16 原生伴侣应用工程：
- **核心策略**：直接复用 `../frontend/dist` 纯静态 Vite SPA（不重写 Web 业务），通过 **Capacitor 8**（`compileSdk=36` / `targetSdk=36`）打入原生 APK，并支持无需重装 APK 的 **Web OTA 热更新**。
- **Android 16 强制 Edge-to-Edge**：通过 `capacitor.config.ts` 内置 `SystemBars` 插件（`insetsHandling: 'css'` + `initialViewportFitValueHint: 'cover'` + `style: 'LIGHT'`），配合 `frontend/index.html` 的 `viewport-fit=cover` 与 `env(safe-area-inset-*)` 确保挖孔、状态栏、底部手势小白条与软键盘零遮挡。
- **原生后台推送保活**：原生 Kotlin `CompanionPushService` 声明 `android:foregroundServiceType="remoteMessaging"`（**严禁使用 `dataSync`**，规避 Android 15/16 的 6 小时强杀配额与开机启动限制），使用独立 OkHttp WebSocket 脱离 WebView 存活，并保留服务端私有 `ntfy` 自动降级兜底。

---

## 一、目录结构与核心配置

```text
mobile/
├── package.json              # Capacitor 8 依赖锁定 (@capacitor/core/cli/android/app 8.x)
├── capacitor.config.ts       # appId='com.rptown.app', appName='潮汐小镇', webDir='../frontend/dist', SystemBars edge-to-edge
├── README.md                 # 构建、动态白名单配置、静态核验、桥接契约与系统保活指南
├── scripts/
│   ├── verify_apk_m5_01.sh           # Android 16 (API 36) remoteMessaging & 零 dataSync 静态合规校验
│   ├── publish_web_bundle.sh         # 2 秒 Web OTA 增量包原子发布脚本 (tide-town-web-*.zip + web-latest.json)
│   └── publish_android_release.sh    # APK 版本元数据解析与原子发布脚本 (android-latest.json)
└── android/                  # Capacitor 8 Android 16 工程骨架 (variables.gradle: compileSdk=36/targetSdk=36)
    ├── variables.gradle
    ├── version.properties            # VERSION_CODE / VERSION_NAME 单一真源
    ├── local.properties.example      # 本机 SDK 路径与可选 rp.cleartextHosts 配置模板
    └── app/src/main/
        ├── AndroidManifest.xml       # 使用 @xml/${networkSecurityConfigRes} 占位符绑定网络安全配置
        ├── res/xml/network_security_config.xml   # 仓库干净基线：全局禁明文，仅放行 127.0.0.1 / localhost
        └── java/com/rptown/app/      # MainActivity / CompanionPushService / BootReceiver / PushPlugin / PushContract / AppUpdaterPlugin / AppUpdaterContract
```

### 网络安全边界说明（与 `capacitor.config.ts` 及 Gradle 保持一致）

- **WebView 来源与混合内容**：`capacitor.config.ts` 中 `server.androidScheme` 默认为 `http`（可通过构建期环境变量 `CAP_ANDROID_SCHEME=https` 切换为 `https`），`hostname: 'localhost'`（符合 W3C Secure Context），并启用 `android.allowMixedContent: true`，避免 Android 16 Chromium WebView 在连接自托管 HTTP 局域网/内网服务时自动将 `<img>`/`<audio>` 子资源静默升级为 `https://` 导致加载失败。
- **OS 级硬边界**：全局 `android:usesCleartextTraffic="true"` **永不开启**。真正的网络明文边界由 Android 系统级 `network_security_config`（`<base-config cleartextTrafficPermitted="false">` + `<certificates src="system" />`）强制执行：
  - 仓库基线 `res/xml/network_security_config.xml` **仅放行** `127.0.0.1` 与 `localhost`（满足 WebView 本地源与 ADB 调试），所有公网/Tailscale HTTPS 域名均走系统 CA TLS；
  - 若需要连接自托管明文 HTTP 主机，必须在本地构建期通过 `rp.cleartextHosts` 显式注入主机列表，Gradle 会严格校验主机格式并生成受限的 `network_security_config_local.xml`（`includeSubdomains="false"`，已被 `.gitignore` 忽略），绝不污染仓库源码。
- **鉴权安全**：设备认证一律使用后端签发的 `base64url` Bearer Token，严禁明文密码、API Key 或签名密钥进入仓库或日志。

---

## 二、前端与原生 Kotlin 桥接契约

### 1. `CompanionPush` 插件方法（JS → Native）

前端桥接封装位于 `frontend/src/lib/nativePush.ts`（Web 浏览器无 Capacitor 时自动安全降级返回 `isNative: false`，零报错），保活体检页位于 `frontend/src/pages/KeepAliveHealthPage.tsx`。原生 Kotlin 插件声明为 `@CapacitorPlugin(name = "CompanionPush")`：

| 方法名 | 入参 | 返回值（JSON） | 说明 |
|---|---|---|---|
| `getKeepAliveStatus()` | 无 | `{ androidApiLevel, notificationsEnabled, batteryOptimizationIgnored, serviceRunning, foregroundServiceType, wsState, wsConnected, serverUrl, lastHeartbeatAtMs, lastHeartbeatAgoSec, lastAckMsgId, lastAckAtMs, lastError }` | **实时查询系统真实状态**（`NotificationManagerCompat.areNotificationsEnabled()`、`PowerManager.isIgnoringBatteryOptimizations()`、OkHttp WS 真实状态与最后一次 `pong` 时间戳），严禁写死假绿灯。 |
| `startService(opts)` | `{ serverUrl: string, token: string }` | `{ ok: boolean, message?: string, code?: string }` | 持久化服务端地址与 `base64url` Token（用于重启恢复），启动 `CompanionPushService`（`remoteMessaging` FGS）并建立独立 OkHttp WebSocket。 |
| `stopService()` | 无 | `{ ok: boolean, message?: string }` | 停止原生前台保活服务并优雅关闭 OkHttp WebSocket。 |
| `requestNotificationPermission()` | 无 | `{ ok: boolean, granted: boolean, message?: string }` | Android 13–16（API 33–36）动态申请 `POST_NOTIFICATIONS` 运行时权限。 |
| `openNotificationSettings()` | 无 | `{ ok: boolean, message?: string }` | 跳转系统应用通知设置（`Settings.ACTION_APP_NOTIFICATION_SETTINGS`）。 |
| `openBatteryOptimizationSettings()` | 无 | `{ ok: boolean, message?: string }` | 跳转系统忽略电池优化 / 后台高耗电设置。 |
| `openAppDetailsSettings()` | 无 | `{ ok: boolean, message?: string }` | 跳转系统应用详情页（`Settings.ACTION_APPLICATION_DETAILS_SETTINGS`），辅助配置系统自启动与未使用应用暂停开关。 |
| `getPendingDeepLink()` | 无 | `{ url?: string \| null, path?: string \| null, characterId?: string \| null }` | 冷启动点击通知进入 App 时返回待跳转目标（如 `/phone/{charId}`）并消费清空。 |

### 2. `CompanionPush` 插件事件（Native → JS）

- `deepLink`：`{ url?: string, path?: string, characterId?: string }`（热启动点击通知拉起会话；亦兼容标准 Android `ACTION_VIEW` Intent 触发 `@capacitor/app` 的 `appUrlOpen`，前端内置 800ms 幂等去重）。
- `statusChanged`：同 `getKeepAliveStatus()` 字段，在 WS 状态切换或权限刷新时主动推送前端更新体检页。

### 3. `AppUpdater` 插件与 2 秒免重装 Web OTA 热更新

原生插件 `AppUpdaterPlugin.kt`（`@CapacitorPlugin(name = "AppUpdater")`）提供两类应用内免折腾更新能力，对接后端 `backend/app/api/app_release.py` 发布的版本清单：

- **2 秒免重装 Web OTA 热更新（日常前端更新首选）**：
  - **服务端发布**：执行 `publish_web_bundle.sh` 后，脚本用 Python 标准库 `zipfile` 对 `frontend/dist` 做确定性压缩，生成 `tide-town-web-<YYYYMMDD>-<sha12>.zip` 并原子写入 `${RP_TOWN_DATA_DIR}/releases/web-latest.json`（含 `bundle_id`、`entry_script`、`sha256`、`min_native_version_code` 与 `changelog`）；
  - **App 自动探测与校验**：App 经认证请求 `GET /api/app/web/latest` 检查新版，若当前原生 `versionCode >= min_native_version_code` 且 `bundle_id` 更新，通过 `GET /api/app/web/download` 流式下载 ZIP；
  - **安全落地与防变砖回滚**：原生侧通过 `downloadAndApplyWebBundle` 执行严格 **Zip Slip / 符号链接 / 压缩炸弹防御** 与 **SHA-256 摘要校验**，校验通过后原子切换 Capacitor WebView 加载目录并瞬间刷新（通常仅需 ~2 秒）；若新包启动失败未能调用 `confirmWebBundleReady`，`guardBeforeBridgeCreate` 会在下次冷启动挂载 WebView 前自动回滚至上一稳定版本（亦支持通过 `resetWebBundle` 手动回退内置包）。
- **APK 整包更新**：校验 `GET /api/app/android/latest`（`android-latest.json`），经带认证的 OkHttp 从 `GET /api/app/android/download` 流式下载并核验 SHA-256 后直接拉起系统安装器。

| 改动类型 | 推荐升级方式 | 是否需重编 / 侧载 APK |
|---|---|---|
| 前端页面、样式、交互、多角色设置项与 Bug 修复 | **2 秒 Web OTA**（`publish_web_bundle.sh`） | **否**（App 内一键热更生效） |
| Kotlin 原生插件、AndroidManifest 权限、Capacitor 插件升级或修改 `rp.cleartextHosts` | **重编并发布 APK**（`assembleDebug` + `publish_android_release.sh`） | **是**（需提升 `version.properties`） |

### 4. 后端 WebSocket 推送与 ACK 协议（对齐 `backend/app/api/map.py` & `dispatcher.py`）

- 连接地址：`wss://<你的服务端域名>/api/ws?client=android_apk`（通过 `Authorization: Bearer <base64url_token>` 认证）
- 心跳机制：每 **35 秒**发送 `{"type":"ping"}`，收到服务端 `{"type":"pong","ts":"..."}` 更新 `lastHeartbeatAtMs`；结合 `ConnectivityManager.NetworkCallback` 监听 Wi-Fi ↔ 蜂窝网络切换并指数退避重连。
- 推送与回执：收到 `{"type":"proactive.push","msg_id":"...","character_id":"...","character_name":"...","body":"..."}` 后：
  1. 立即回发 `{"type":"ack","msg_id":"<msg_id>"}`（供后端标记 `proactive_records.status='acked'`，避免触发 20s 超时降级 `ntfy`）；
  2. 通过高优先级通知频道 `channel_chat` 弹出系统通知，点击后携带 Deep Link `rptown://phone/<character_id>` 打开对应角色手机聊天页；
  3. 前台保活常驻通知使用独立低干扰频道 `channel_keepalive`（`IMPORTANCE_MIN` 静音折叠）。

---

## 三、本地配置、Android 16 构建与合规校验

### 1. 环境前置

```bash
java -version                               # 需 JDK 21（Capacitor 8 + AGP 8.x 要求）
echo "$ANDROID_HOME"                        # 指向本机 Android SDK 根目录
ls "$ANDROID_HOME/platforms"                # 构建 API 36 需 platforms/android-36
ls "$ANDROID_HOME/build-tools"              # 构建 API 36 需 build-tools/36.0.0
```

若本机 Android SDK 尚未安装 API 36，可仅安装最小编译组件（无需拉取模拟器系统镜像）：

```bash
export ANDROID_HOME=/path/to/android-sdk
export PATH="$ANDROID_HOME/cmdline-tools/latest/bin:$ANDROID_HOME/platform-tools:$PATH"
yes | sdkmanager --licenses
sdkmanager "platforms;android-36" "build-tools;36.0.0"
```

### 2. 可选本地配置（均已被 `.gitignore` 忽略，零配置亦可直接编过）

1. **前端默认服务端地址与快捷预设（`frontend/.env.local`）**：
   从 [`frontend/.env.example`](../frontend/.env.example) 复制创建 `frontend/.env.local`，按需填入 `VITE_DEFAULT_API_BASE` 与 `VITE_SERVER_PRESETS`（例如 `https://town.example.com` 或 `http://198.51.100.20:8411`）。如留空，App 首次打开时会自动展开地址输入框，由用户手动输入保存。
2. **Android SDK 路径与明文 HTTP 白名单（`mobile/android/local.properties`）**：
   从 [`mobile/android/local.properties.example`](android/local.properties.example) 复制创建 `mobile/android/local.properties`：
   ```properties
   sdk.dir=/path/to/android-sdk
   # 可选：仅当自托管后端使用明文 HTTP（如局域网/私网 IP）时填写，逗号或空格分隔
   # rp.cleartextHosts=198.51.100.20,203.0.113.10
   ```
   > 额外明文主机列表读取优先级：Gradle 参数 `-PrpCleartextHosts=...` > 环境变量 `RP_TOWN_CLEARTEXT_HOSTS` > `local.properties` 中的 `rp.cleartextHosts`。主机格式须严格匹配合法域名或 IPv4，非法输入会直接中止构建。

### 3. 同步前端静态产物并编译 APK

```bash
# 1) 构建 frontend/dist（自动读取 frontend/.env.local）并同步进 Android assets
cd mobile
pnpm install
pnpm run build:sync

# 2) 使用 Gradle Wrapper 编译 Debug APK（首次运行会按 gradle-wrapper.properties 下载 Gradle 8.14.3）
cd android
./gradlew assembleDebug
```

产物路径：`mobile/android/app/build/outputs/apk/debug/app-debug.apk`。
运行 Kotlin 契约单测：`./gradlew testDebugUnitTest`。

### 4. M5-01 APK 静态合规校验（发布/侧载前必跑）

直接运行校验脚本（自动验证 `compileSdk=36`、`targetSdk=36`、全部必需权限、`CompanionPushService` 的 `remoteMessaging` 声明、Deep Link，以及反向红线零 `dataSync`）：

```bash
bash mobile/scripts/verify_apk_m5_01.sh
```

### 5. 发布 Web OTA 热更新包或 APK 版本包

```bash
# 仅更新前端界面（2 秒免重装热更，无需重编 APK）：
pnpm --dir frontend run build
bash mobile/scripts/publish_web_bundle.sh --changelog "v1.0.0 多角色接力与随时插话体验升级"

# 发布新的原生 APK 供 App 内检测下载（涉及原生代码或白名单变更时使用）：
bash mobile/scripts/publish_android_release.sh --changelog "v1.0.0 Android 16 伴侣端正式版"
```

> 发布目录默认按 `RP_TOWN_RELEASES_DIR` > `${RP_TOWN_DATA_DIR}/releases` > `<repo>/data/releases` 自动解析。

### 6. 通过 ADB 侧载至 Android 真机

```bash
adb connect <你的手机内网IP>:5555
adb install -r mobile/android/app/build/outputs/apk/debug/app-debug.apk
```

> 部分国内定制 ROM 在 ADB 侧载时会弹出系统安全安装确认框，请在真机屏幕上手动确认允许安装。

---

## 四、国内 Android ROM（如 OriginOS 等）后台保活白名单配置

多数国内 Android 16 定制系统对后台长连接与进程有较严格的省电管控；安装 APK 后建议在手机端一次性完成以下四项配置（可直接在 App 内 **「保活体检页」** 一键跳转对应系统设置页面）：

1. **允许自启动（开机自启 + 后台拉起）**
   - 路径示例：`系统管家 → 应用管理 → 权限管理 → 自启动 → 开启「潮汐小镇」`
   - 作用：配合 `RECEIVE_BOOT_COMPLETED`，手机重启解锁后自动恢复推送长连接。
2. **允许后台高耗电（忽略电池优化）**
   - 路径示例：`设置 → 电池 → 后台耗电管理 → 潮汐小镇 → 允许后台高耗电`
   - 作用：避免息屏后系统冻结 OkHttp WebSocket 套接字。
3. **关闭「暂停未使用应用的活动」**
   - 路径示例：`设置 → 应用与权限 → 应用管理 → 潮汐小镇 → 关闭「暂停未使用应用的活动」`
   - 作用：防止多日未打开前台界面时系统回收通知权限或清理后台任务。
4. **多任务卡片加锁 + 核对双通知频道**
   - 进入最近任务列表，锁定「潮汐小镇」任务卡片；
   - 进入系统通知管理：保持 `channel_keepalive`（静音折叠、不弹窗）开启以维持前台服务，保持 `channel_chat`（允许锁屏显示、横幅弹窗与提示音）开启以接收角色消息。

### 容灾降级说明

即使在极端场景下系统强行停止了 App 进程，或网络中断导致原生 WebSocket 离线，后端 `PushDispatcher` 会在检测到原生 WS 离线或 **ACK 超时（默认 20 秒）** 后，自动切换至自建私有 `ntfy` 渠道补发通知（流水表记录 `status='fallback_sent'`、`fallback_used=1`），确保角色主动消息不漏接。
