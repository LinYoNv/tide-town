# 潮汐小镇 · Tide Town — 外部 Agent 世界地图包规范与接入指南

> **协议标识**：`format: "tide-town-world-pack"` · `schema_version: 1`
> **适用对象**：希望使用外部 AI Agent（Claude / ChatGPT / Cursor / Antigravity 等）或自定义脚本生成完整世界观与双层地图，并**一键导入即可游玩**的自托管用户与开发者。
> **安全约定**：本文所有示例均使用本机占位地址 `http://127.0.0.1:8410` 与 `<YOUR_PASSWORD>`，零真实凭据、零外部绑定。

---

## 一、双轨建图总览

潮汐小镇内置经典默认世界 **「潮汐小镇」（`tide_town`）**，同时支持创建与无缝切换任意数量的新世界观（切换世界会保留各世界的历史消息、世界书与角色卧室/位置档案，绝不删除原有数据）：

1. **应用内可视化 / AI 建图（零代码）**
   - 在 Web 端进入 **「设置 → 世界与地图 → 创建新世界」**：
     - 可直接输入世界观灵感，让内置 AI 规划完整世界设定、多场所/多楼层/房间结构、语义角色、随世界词条与英文生图提示词；
     - 若已配置生图引擎（NovelAI 原生 / 兼容中转 / OpenAI Image），可在应用内一键触发后台串行补全总览图、楼层平面图与房间背景图；
     - 也可选择空白创建或上传已有地图包，并随时在地图页拖拽微调坐标、增删楼层（如 `2F`、`B1` 密室）或手动替换底图。
2. **外部 Agent 生成 + 一键导入（本规范重点）**
   - 直接把本文末尾的 **[「开箱即用 · 复制给外部 Agent 的提示词模板」](#七开箱即用--复制给外部-agent-的提示词模板)** 发给任意外部 Agent；
   - 让 Agent 生成符合 `tide-town-world-pack` v1 规范的 `.json` 文件或含图片的 `.zip` 地图包；
   - 通过 **Web 端上传** 或 **REST API 预检 → 正式导入并激活**，即可立刻切换进入新世界开始 24 小时多角色生活。

> [!TIP]
> **没有配图也能立刻玩**：地图包中的所有图片字段（`*_asset`）均完全可选。缺图时，前端会自动降级渲染**动态通用简图 SVG**（L1 交互坐标地图 + L2 按房间坐标自动排布的建筑平面简图），所有对话、漫游、排班与楼层切换功能 100% 立即可用。包内附带的英文生图提示词（`*_prompt`）也会随世界落库，日后随时可一键补图。

---

## 二、快速上手（3 步走）

### 路线 A：Web 端可视化导入（最省心）

1. 将本文末尾的提示词模板发给外部 Agent，拿到生成的 `<world_id>.json` 或 `<world_id>.zip`；
2. 打开潮汐小镇 Web 端，进入 **「设置 → 世界与地图 → 创建新世界 → 导入地图包」**；
3. 上传 `.json` 或 `.zip` 文件，查看自动校验摘要与 ID 重映射提示后，点击 **导入并激活** 即可立即游玩。

### 路线 B：REST API 自动化导入（适合外部 Agent / 脚本直连）

以下示例以本机默认端口 `http://127.0.0.1:8410` 为例；如部署在远程服务器，请将 `BASE_URL` 替换为你的实际地址（生产环境强烈建议 HTTPS）。

```bash
export BASE_URL="http://127.0.0.1:8410"

# 第 1 步：使用主密码换取 30 天有效的 Bearer Token
export TOKEN=$(curl -sS -X POST "${BASE_URL}/api/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"password":"<YOUR_PASSWORD>","device_name":"world-agent","device_type":"web","issue_token":true}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['token'])")

# 第 2 步：预检校验（dry_run=true，零数据库写入；若有 errors[{path, message}] 可直接交由 Agent 自修复）
curl -sS -X POST "${BASE_URL}/api/worlds/import?dry_run=true" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  --data-binary @astral-academy.json

# 第 3 步：校验通过（valid: true）后，正式导入并立即激活为当前世界
curl -sS -X POST "${BASE_URL}/api/worlds/import?activate=true" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  --data-binary @astral-academy.json
```

> 若导入的是含图 `.zip` 包（或通过表单上传 `.json`），只需将上述第 2、3 步改用 `multipart/form-data` 的 `-F "file=@astral-academy.zip"` 即可（详见下一节）。

---

## 三、鉴权与核心 API 列表

除 `POST /api/auth/login` 与 `GET /api/health` 外，所有世界与地图接口均需鉴权，支持以下两种方式之一：
- **Bearer Token（推荐外部 Agent 使用）**：在请求头附加 `Authorization: Bearer <TOKEN>`；
- **HttpOnly Cookie**：浏览器或 `curl -c cookies.txt -b cookies.txt` 会话登录。

> [!WARNING]
> **登录限流与字段约束**：
> - `POST /api/auth/login` 受单 IP 滑动窗口防爆破限流保护（默认 300 秒内最多 5 次失败尝试），请妥善复用已签发的 30 天 Token，避免每次请求重复登录。
> - `device_type` 仅允许 `"web"` 或 `"android_apk"`，外部 Agent 请固定传入 `"web"`。

### 1. 登录获取 Bearer Token

```bash
curl -sS -X POST "http://127.0.0.1:8410/api/auth/login" \
  -H "Content-Type: application/json" \
  -d '{
    "password": "<YOUR_PASSWORD>",
    "device_name": "world-agent",
    "device_type": "web",
    "issue_token": true
  }'
```

响应示例：
```json
{
  "authenticated": true,
  "device_name": "world-agent",
  "device_type": "web",
  "expires_at": "2027-01-09T12:00:00+00:00",
  "token": "<BEARER_TOKEN>"
}
```

### 2. 获取机器可读 JSON Schema 与全部允许枚举

推荐具备网络/终端能力的外部 Agent 在生成地图包前先拉取实时 Schema，避免字段名或枚举幻觉：

```bash
curl -sS "http://127.0.0.1:8410/api/worlds/schema" \
  -H "Authorization: Bearer <BEARER_TOKEN>"
```

### 3. 导出已有世界（推荐导出内置 `tide_town` 作最佳范例）

支持导出为纯 JSON 或包含 `manifest.json` + `assets/*` 的完整 ZIP 包：

```bash
# 导出为纯 JSON（不含二进制图片，适合给外部 Agent 作结构参考）
curl -sS "http://127.0.0.1:8410/api/worlds/tide_town/export?format=json&include_assets=false" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -o tide-town-example.json

# 导出为含完整底图素材的 ZIP 地图包
curl -sS "http://127.0.0.1:8410/api/worlds/tide_town/export?format=zip&include_assets=true" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -o tide-town-pack.zip
```

### 4. 预检校验地图包（`dry_run=true`，零写入）

`POST /api/worlds/import` 同时支持 `application/json` 直传与 `multipart/form-data` 上传 `.json` / `.zip` 文件。带 `dry_run=true` 时仅执行完整结构、枚举、引用与资源安全校验，**不写入数据库或磁盘**，并返回精准的 `errors[{path, message}]` 供外部 Agent 定位并自修复：

```bash
# 方式 1：application/json 直传预检
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/import?dry_run=true" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -H "Content-Type: application/json" \
  --data-binary @astral-academy.json

# 方式 2：multipart/form-data 上传 .zip（或 .json）预检
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/import?dry_run=true" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -F "file=@astral-academy.zip"
```

典型响应结构：
```json
{
  "valid": true,
  "dry_run": true,
  "errors": [],
  "warnings": [],
  "summary": {
    "world_id": "astral_academy",
    "world_name": "星轨学院",
    "theme_key": "starry_academy",
    "place_count": 3,
    "floor_count": 5,
    "room_count": 9,
    "worldbook_count": 2,
    "asset_count": 0
  },
  "id_remaps": {
    "places": {},
    "rooms": {},
    "worldbook_entries": {}
  }
}
```

校验失败时 `valid` 为 `false`，`errors` 中逐条指明出错路径与原因，例如：
```json
{
  "valid": false,
  "errors": [
    {
      "path": "places[0].rooms[1].floor_id",
      "message": "floor_id '3f' 未在所属场所 places[0].floors 中定义"
    }
  ]
}
```

### 5. 正式导入并激活（支持 `.json` 与 `.zip`）

单事务原子落盘，任一步失败均自动完整回滚并清理临时落盘资产。可选查询参数：
- `activate=true`：导入完成后立即切换为当前活跃世界（默认 `false`）；
- `overwrite_world_id=<world_id>`：覆盖更新指定的既有自定义世界（禁止覆盖内置 `tide_town`）。

```bash
# 方式 1：application/json 直接导入并激活
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/import?activate=true" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -H "Content-Type: application/json" \
  --data-binary @astral-academy.json

# 方式 2：multipart/form-data 上传含图 .zip 并激活
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/import?activate=true" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -F "file=@astral-academy.zip"
```

### 6. 原子切换激活世界

```bash
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/astral_academy/activate" \
  -H "Authorization: Bearer <BEARER_TOKEN>"
```

切换时的原子保障：
1. 自动快照保存所有角色在旧世界的当前房间、卧室归属与偏好房间到 `character_world_profiles`；
2. 取消所有进行中的跨建筑步行动画；
3. 原子切换 `active_world_id`，同步世界提示词、地图配置并将主角落位至新世界的 `default_spawn_room_id`；
4. 自动恢复角色在目标世界的档案（首次进入新世界时自动为角色分配未被占用的 `char_bedroom` 并落位于出生点），并向在线客户端广播 `world.switched` 事件。

### 7. 可选：调用后端已配置生图引擎自动补全底图

如果导入的是无图纯 JSON 包（但填写了英文 `*_prompt`），且你已在 **「设置 → 生图引擎」** 配好画图后端，可触发后台串行队列自动补全缺失图片（单张失败不中断后续任务，成图永久落盘到该世界隔离资产目录，脱离画廊 LRU 淘汰）：

```bash
# 触发批量补全缺失的总览图、楼层平面图与房间背景图
curl -sS -X POST "http://127.0.0.1:8410/api/worlds/astral_academy/generate-assets" \
  -H "Authorization: Bearer <BEARER_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "include_overview": true,
    "include_floorplans": true,
    "include_rooms": true,
    "overwrite_existing": false
  }'

# 查询该世界最新一次批量生图任务进度
curl -sS "http://127.0.0.1:8410/api/worlds/astral_academy/generate-assets/latest" \
  -H "Authorization: Bearer <BEARER_TOKEN>"
```

> 若未配置生图引擎，该接口会显式返回 `HTTP 400`（错误码 `ERR_IMAGE_GEN_NOT_CONFIGURED`），不影响继续以动态简图 SVG 游玩。

### 附：世界管理相关接口速查表

| 方法与路径 | 用途说明 |
|---|---|
| `GET /api/worlds` | 列出所有世界（含内置 `tide_town` 与当前激活标记） |
| `GET /api/worlds/{world_id}` | 查看指定世界完整详情 |
| `POST /api/worlds` / `PUT /api/worlds/{world_id}` / `DELETE /api/worlds/{world_id}` | 创建、更新或删除自定义世界（禁止删除内置 `tide_town` 或当前激活世界） |
| `POST /api/worlds/ai-plan` | 调用应用内 LLM 根据一句话灵感生成合法 `tide-town-world-pack` 草稿 |
| `POST /api/worlds/{world_id}/generate-assets/single` | 为单个目标（总览/楼层/房间/封面）单独生成或重画一张底图 |
| `POST /api/worlds/{world_id}/generate-assets/{job_id}/cancel` | 取消进行中的批量生图队列任务 |

---

## 四、`tide-town-world-pack`（`schema_version: 1`）完整字段规范

### 1. 顶层对象

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `format` | `string` | 是 | 固定值 `"tide-town-world-pack"` |
| `schema_version` | `integer` | 是 | 固定值 `1` |
| `world` | `object` | 是 | 世界观元信息、视觉主题与核心房间指针 |
| `overview` | `object` | 否 | L1 世界全景总览昼/夜底图与英文生图提示词 |
| `places` | `array<object>` | 是 | 场所列表（至少 1 个启用场所，且整个世界至少有 1 间启用房间） |
| `worldbook_entries` | `array<object>` | 否 | 随本世界附带的世界书词条，导入后自动隔离绑定至本世界 |

### 2. `world` 对象

| 字段 | 类型 | 必填 | 默认值 / 约束 | 说明 |
|---|---|---|---|---|
| `id` | `string` | 是 | `^[A-Za-z0-9_-]{1,64}$`，且不得包含连续双下划线 `__` | 世界唯一英文标识（不可包含 `__`，不可与内置 `tide_town` 冲突覆盖） |
| `name` | `string` | 是 | 非空，建议 ≤ 32 字 | 世界显示名称（如 `"星轨学院"`） |
| `badge_char` | `string` | 否 | 建议 1 个汉字/字母 | 导航与徽章展示单字（如 `"星"`） |
| `subtitle` | `string` | 否 | `""` | 世界副标题/氛围短句 |
| `genre_style` | `string` | 否 | `"slice_of_life"` | 题材标签（如 `slice_of_life` / `starry_academy` / `cyberpunk` / `ink_wash` / `gothic_mystery` / `fantasy`） |
| `theme_key` | `string` | 否 | `"warm_paper"` | **五套内置 UI 视觉皮肤枚举**，见下表 |
| `world_prompt` | `string` | 否 | 上限 20,000 字；**强烈建议 300~1000 字** | 注入所有角色对话静态前缀的世界观核心设定。默认 `slot_town_world` 槽位预算为 **`1200` 字**，控制在 300~1000 字可确保完整不截断且保持高 KV-Cache 命中率 |
| `visual_style_prompt` | `string` | 否 | 英文画风标签 | 本世界生图时的全局风格前缀（自动覆写并屏蔽默认人物画师槽） |
| `map_negative_prompt` | `string` | 否 | 英文负面词 | 本世界附加的生图负面提示词（会与系统内置防人物/防文字基础负面词去重拼接） |
| `home_place_id` | `string \| null` | 否 | 须匹配包内某 `place.id` | 主居所场所 ID，用于「回到住处」快捷入口及日程归家/外出分类 |
| `default_spawn_room_id` | `string \| null` | 否 | 须匹配包内某启用 `room.id` | 首次切换进入该世界时，主角与角色的默认落脚房间（建议指向 `living` 客厅/公共交谊厅） |
| `user_bedroom_room_id` | `string \| null` | 否 | 须匹配包内某 `room.id` | 主角专属卧室 ID（建议对应 `room_role: "user_bedroom"` 的房间） |

#### `theme_key` 五套内置视觉皮肤枚举

| `theme_key` 枚举值 | 主题名 | 视觉气质与适用题材 |
|---|---|---|
| `warm_paper` | 暖纸绘本 | 温暖米白、鼠尾草绿与陶土暖橙（默认，适合海滨小镇、日常治愈、校园生活） |
| `cyber_neon` | 赛博霓虹 | 深邃夜幕基底配霓虹青紫高光（适合赛博都市、近未来科幻、霓虹夜街） |
| `ink_wash` | 水墨国风 | 温润宣纸、青黛远山与朱砂印红（适合古风仙侠、江湖客栈、东方志怪） |
| `starry_academy` | 星轨学院 | 午夜星蓝配温润鎏金星辉（适合魔法学园、星际观测站、奇幻高校） |
| `gothic_crimson` | 哥特绯红 | 暗丝绒黑曜配酒红与复古黄铜（适合欧式古堡、维多利亚悬疑、暗夜庄园） |

### 3. `overview` 对象（可选）

| 字段 | 类型 | 说明 |
|---|---|---|
| `day_asset` | `string \| null` | L1 白天总览底图：ZIP 内相对路径（如 `"assets/overview-day.png"`）或 JSON 内联 `data:image/png;base64,...`；省略则用动态简图 SVG |
| `night_asset` | `string \| null` | L1 深夜总览底图（可选；仅提供白天图时前端也会自动叠加四时段光影氛围） |
| `day_prompt` | `string` | 纯英文鸟瞰俯视总览图正向提示词（**严禁人物与文字**） |
| `night_prompt` | `string` | 纯英文深夜俯视总览图正向提示词（**严禁人物与文字**） |

### 4. `places[]` 场所对象

| 字段 | 类型 | 必填 | 默认值 / 约束 | 说明 |
|---|---|---|---|---|
| `id` | `string` | 是 | `^[A-Za-z0-9_-]{1,64}$` | 场所唯一 ID（跨世界冲突时系统会自动安全重映射） |
| `name` | `string` | 是 | `1 ~ 64` 字 | 场所名称 |
| `description` | `string` | 否 | `≤ 4000` 字 | 场所环境与氛围描写（进入提示词与界面卡片） |
| `category` | `string` | 否 | `"public"` | 常用值：`residential`、`commercial`、`outdoor`、`public`、`academy`、`fantasy`、`scifi`、`landmark`、`secret`、`custom`（支持任意安全 slug `^[a-z0-9_-]{1,32}$`） |
| `map_x` / `map_y` | `number` | 否 | `0 ~ 100`（建议 `16 ~ 84`） | L1 总览底图上的百分比中心坐标，多个场所之间建议保持 ≥ 22 的间距防卡片遮挡 |
| `icon` | `string` | 否 | Lucide 图标名（≤ 64 字） | 如 `home`、`coffee`、`trees`、`book-open`、`sparkles`、`compass`、`castle`、`landmark`、`building` |
| `sort_order` | `integer` | 否 | 递增序号 | 展示排序权重 |
| `enabled` | `boolean` | 否 | `true` | 是否启用 |
| `cover_asset` | `string \| null` | 否 | 相对路径或 Data URL | 场所封面图（可选） |
| `cover_prompt` | `string` | 否 | `""` | 场所封面英文生图提示词 |
| `floors` | `array<object>` | 否 | `1 ~ 20` 层（缺省自动补 `1f`） | 建筑楼层定义列表 |
| `rooms` | `array<object>` | 是 | 至少包含 1 间房 | 属于该场所的房间列表 |

#### 4.1 `places[].floors[]` 楼层对象

| 字段 | 类型 | 必填 | 约束 | 说明 |
|---|---|---|---|---|
| `id` | `string` | 是 | `^[a-z0-9_-]{1,24}$` | 楼层标识。遵循 `1f`、`2f`、`3f`、`b1`、`b2` 命名可被漫游路径引擎自动识别上下楼高度 |
| `name` | `string` | 是 | 非空 | 楼层展示名（如 `"一楼 · 交谊区"`、`"地下室 · 星穹密室"`） |
| `sort_order` | `integer` | 否 | 递增序号 | 楼层切换标签顺序 |
| `floorplan_asset` | `string \| null` | 否 | 相对路径或 Data URL | L2 楼层平面底图（缺省时渲染动态平面简图 SVG） |
| `floorplan_prompt` | `string` | 否 | `""` | 纯英文 2D 建筑顶视剖面平面图提示词（建议含 `2D top-down architectural cutaway floorplan, no humans, no text`） |

#### 4.2 `places[].rooms[]` 房间对象

| 字段 | 类型 | 必填 | 默认值 / 约束 | 说明 |
|---|---|---|---|---|
| `id` | `string` | 是 | `^[A-Za-z0-9_-]{1,64}$` | 房间唯一 ID（包内唯一；与其他世界撞名会自动重映射） |
| `floor_id` | `string` | 否 | 须存在于所属 `place.floors[].id` | 房间所在楼层 ID（单层省略时默认归属首层） |
| `name` | `string` | 是 | `1 ~ 64` 字 | 房间名称 |
| `description` | `string` | 否 | `≤ 4000` 字 | 房间陈设与氛围描述（直接注入角色实时场景上下文） |
| `room_role` | `string` | 否 | `"general"` | 房间语义角色，控制排班与卧室隐私（详见下表） |
| `auto_schedule_excluded` | `boolean` | 否 | `false` | 设为 `true` 时，后台 24h 自动排班与随机漫游绝不会把角色排入该房间 |
| `room_x` / `room_y` | `number` | 否 | `0 ~ 100`（建议 `18 ~ 82`） | L2 楼层平面图上的百分比坐标，同层多房间建议均匀错开 |
| `icon` | `string` | 否 | Lucide 图标名 | 如 `sofa`、`utensils`、`bath`、`bed`、`bed-double`、`book-open`、`sparkles`、`key-round`、`cup-soda`、`trees` |
| `sort_order` | `integer` | 否 | 递增序号 | 展示排序 |
| `enabled` | `boolean` | 否 | `true` | 是否启用 |
| `bg_asset` | `string \| null` | 否 | 相对路径或 Data URL | 房间聊天背景图（可选） |
| `bg_prompt` | `string` | 否 | `""` | 纯英文室内场景氛围图提示词（**严禁人物与文字**） |

### 5. `room_role` 枚举说明：排班与卧室隐私控制

`room_role` 彻底替代了旧版硬编码房间名，决定 24h 自动排班引擎、角色入住分配与隐私门禁的行为：

| `room_role` | 语义含义 | 排班与隐私行为 |
|---|---|---|
| `general` | 通用空间 | 正常参与日常活动与自由漫游 |
| `living` | 客厅 / 公共起居区 | 多人自然聚集与社交的核心区域，最适合作为 `default_spawn_room_id` |
| `kitchen` | 厨房 / 茶水间 | 备餐、泡茶等生活片段偏好空间 |
| `bath` | 浴室 / 洗漱区 | 洗漱类生活空间，保持基本私密礼仪 |
| `user_bedroom` | **主角专属卧室** | 对应 `world.user_bedroom_room_id`；角色自动排班不会擅自闯入，仅在主角主动邀请或共处剧情下进入 |
| `char_bedroom` | **角色专属卧室** | 首次切换至新世界时，系统会自动为尚未分配卧室的角色绑定一间空闲的 `char_bedroom`，用于夜间睡眠、睡眠门禁与睡前日记，且其他角色排班不会侵占他人卧室。**建议至少预留 2 间以上** |
| `public` | 公共外出场所 | 教室、茶亭、书店、观测台、广场等，构成角色白天外出排班与偶遇的核心池 |
| `private_excluded` | **隐秘 / 禁排空间** | 如地下室、禁书库、秘境暗室；自动等价排除日常随机排班（建议同时显式标 `auto_schedule_excluded: true`），不会在角色普通日程中突然泄露，仅在用户主动前往或剧情引导时进入 |

### 6. `worldbook_entries[]` 可选随世界词条

导入时会一并写入世界书并自动打上 `scope_world_id = <world.id>`，仅在该世界激活时生效，避免跨世界设定串味：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `id` | `string` | 否 | 自动生成 | 词条标识（可选） |
| `name` | `string` | 是 | — | 词条标题 |
| `content` | `string` | 是 | — | 词条正文（支持中文设定细节） |
| `enabled` | `boolean` | 否 | `true` | 是否启用 |
| `trigger_mode` | `string` | 否 | `"keyword"` | `"constant"`（常驻注入）或 `"keyword"`（命中关键词动态注入） |
| `keywords` | `array<string>` | 否 | `[]` | 主触发关键词列表（`keyword` 模式必填） |
| `secondary_keys` | `array<string>` | 否 | `[]` | 次级过滤关键词（可选） |
| `secondary_logic` | `string` | 否 | `"and_any"` | `and_any` / `and_all` / `not_any` / `not_all` |
| `scan_depth` | `integer` | 否 | `6` | 扫描近期对话轮数 |
| `insertion_slot` | `string \| null` | 否 | `null` | 指定插入槽位（默认按触发模式自动选择） |
| `priority` | `integer` | 否 | `100` | 优先级权重 |
| `scope_place_id` | `string \| null` | 否 | `null` | 仅在指定场所生效（填包内 `place.id`，自动跟随 ID 重映射） |
| `scope_room_id` | `string \| null` | 否 | `null` | 仅在指定房间生效（填包内 `room.id`，自动跟随 ID 重映射） |

---

## 五、ZIP 地图包目录结构、图片规格与 ID 冲突重映射

### 1. ZIP 地图包标准目录结构

当外部 Agent（或你本人）顺带生成了底图时，推荐打包为标准 `.zip` 文件上传导入（纯 JSON 也支持内联 `data:image/...;base64,...`，但多张图时 ZIP 更轻便）：

```text
astral-academy.zip
├── manifest.json                         # 位于 ZIP 根目录，内容即 tide-town-world-pack JSON
└── assets/                               # 所有图片统一放在相对子目录下
    ├── overview-day.png                  # overview.day_asset = "assets/overview-day.png"
    ├── overview-night.png                # overview.night_asset = "assets/overview-night.png"
    ├── floorplan-dorm-1f.jpg             # places[0].floors[0].floorplan_asset
    ├── floorplan-dorm-2f.jpg             # places[0].floors[1].floorplan_asset
    ├── room-dorm-lounge.png              # places[0].rooms[0].bg_asset
    └── room-obs-dome.png                 # places[1].rooms[0].bg_asset
```

### 2. 图片规格与安全校验红线

| 检查项 | 规范要求 |
|---|---|
| **支持格式** | `PNG`、`JPEG`、`WEBP`、`GIF`（后端按文件头 magic bytes 校验真实格式） |
| **单图大小上限** | **`≤ 15 MB`** |
| **ZIP 安全限额** | 文件总数 **`≤ 60` 个**，解压后总字节 **`≤ 64 MiB`**；严禁 `..` 路径穿越或绝对路径（防 Zip Slip） |
| **推荐分辨率（横图）** | **L1 总览图 & L2 楼层平面图**：`1344 × 768`（16:9 最佳）<br>**L2 房间背景图 & 场所封面**：`1216 × 832`（3:2，亦兼容 `1344 × 768`） |
| **构图硬禁区** | 所有地图/平面图/房间图均须 **零人物（`no humans`）**、**零文字/路牌/水印/地图图例/UI 边框** |
| **无图降级机制** | 任意图片缺失均自动降级为**动态通用简图 SVG**，且自定义世界绝不会误回退到内置「潮汐小镇」的默认海滨底图 |

### 3. ID 冲突自动重映射（零心智负担）

无需担心你的自定义世界和内置 `tide_town` 或其他世界撞 ID（例如都用了 `home`、`cafe`、`living`、`bedroom_1`）：
- 导入引擎若检测到包内某个 `place.id` 或 `room.id` 与数据库中其他世界已有主键冲突，会自动将其安全重映射为 **`{world_id}__{orig_id}`**（超长时自动安全截断至 ≤ 64 字符）；
- 包内全部关联引用——包括 `world.home_place_id`、`world.default_spawn_room_id`、`world.user_bedroom_room_id`、`rooms[].place_id`、`worldbook_entries[].scope_place_id`、`worldbook_entries[].scope_room_id` 以及对应的 `assets` 资产绑定——都会**同步自动改写**；
- 最终的映射明细会在响应体 `id_remaps` 中完整返回（`dry_run=true` 阶段即可提前预览）。

---

## 六、完整最小可用 JSON 范例（星轨学院）

以下范例是一个可直接保存为 `astral-academy.json` 并立即导入游玩的完整世界包（无内嵌图片，导入后以星轨学院主题 + 动态通用简图立即可玩，且内含完整英文 `*_prompt` 随时支持一键生图补全）：

```json
{
  "format": "tide-town-world-pack",
  "schema_version": 1,
  "world": {
    "id": "astral_academy",
    "name": "星轨学院",
    "badge_char": "星",
    "subtitle": "浮空星环与观测钟楼交织的夜空学园",
    "genre_style": "starry_academy",
    "theme_key": "starry_academy",
    "world_prompt": "星轨学院坐落于群山云海之上的浮空石台，终年可见清澈银河与缓慢旋转的青铜星环，空气里常带着微凉的松木与花茶香气。学院采用宽松的导师与研修生共居制，不设森严等级：白昼里，大家按各自步调前往天球观测塔测绘星图、在钟楼庭院的银铃喷泉与紫藤茶亭品茶闲谈，或在星光宿舍楼整理观星手记；入夜后，石板路与宿舍楼的暖黄星晶提灯依次亮起，大家在一楼壁炉交谊厅分享宵夜与白天的见闻，夜深后回到各自独立寝室休息与写日记。这里的星术只用于点亮提灯、预报天象、温茶与保存记忆，没有沉重的末世危机或战斗冲突，整体基调温暖、宁静而略带浪漫奇幻的日常感。主角与同伴同住在星光宿舍楼，各自拥有私密卧室，日常相处既保有默契与边界感，也随时欢迎在公共厅堂或庭院自然偶遇、结伴漫步。",
    "visual_style_prompt": "anime background art, delicate painterly watercolor and fine ink, starry academy aesthetic, deep twilight indigo and warm antique gold lighting, soft celestial motifs, serene atmospheric perspective",
    "map_negative_prompt": "modern skyscrapers, cars, traffic, neon billboard, horror, gloomy, photorealistic, 3d render",
    "home_place_id": "starlight_dorm",
    "default_spawn_room_id": "dorm_lounge",
    "user_bedroom_room_id": "dorm_my_room"
  },
  "overview": {
    "day_asset": null,
    "night_asset": null,
    "day_prompt": "no humans, masterpiece, best quality, gentle bird's-eye view top-down diorama map of a serene fantasy celestial academy on a mountain terrace, soft golden twilight afternoon sky, stone pathways and gardens connecting three distinct landmarks with open grassy breathing room around each: a warm stone-and-timber two-story dormitory hall with glowing lanterns in the upper left, a tall brass-domed astronomical observatory tower in the upper right, and a peaceful stone courtyard with a silver fountain and wisteria tea pavilion in the lower center, anime background art, painterly watercolor, no text, no labels, no watermark, no ui",
    "night_prompt": "no humans, masterpiece, best quality, gentle bird's-eye view top-down diorama map of a serene fantasy celestial academy under a clear starry midnight sky with glowing crescent moon, warm golden window lights in the upper-left dormitory hall, shimmering brass dome on the upper-right observatory tower, softly lit silver fountain and wisteria pavilion in the lower center, anime background art, painterly watercolor, no text, no labels, no watermark, no ui"
  },
  "places": [
    {
      "id": "starlight_dorm",
      "name": "星光宿舍楼",
      "description": "爬满常春藤的二层暖石宿舍楼，一楼是点着壁炉的交谊区与茶水间，二楼分布着主角与同伴各自独立的寝室。",
      "category": "residential",
      "map_x": 24,
      "map_y": 30,
      "icon": "home",
      "sort_order": 1,
      "enabled": true,
      "cover_asset": null,
      "cover_prompt": "no humans, masterpiece, best quality, exterior view of a cozy two-story stone and oak academy dormitory covered in ivy with warm glowing arched windows under twilight sky, anime background art, no text, no watermark",
      "floors": [
        {
          "id": "1f",
          "name": "一楼 · 交谊区",
          "sort_order": 1,
          "floorplan_asset": null,
          "floorplan_prompt": "no humans, 2D top-down architectural cutaway floorplan of a cozy academy dormitory first floor, warm oak floorboards, left side common lounge with fireplace and plush sofas, right side tidy tea pantry with wooden counter, clean clear room layout, painterly illustration, no text, no labels, no furniture clutter, no ui"
        },
        {
          "id": "2f",
          "name": "二楼 · 寝室层",
          "sort_order": 2,
          "floorplan_asset": null,
          "floorplan_prompt": "no humans, 2D top-down architectural cutaway floorplan of a cozy academy dormitory second floor, central timber hallway connecting three distinct private bedrooms with beds, desks, and bay windows, warm lantern glow, painterly illustration, no text, no labels, no ui"
        }
      ],
      "rooms": [
        {
          "id": "dorm_lounge",
          "floor_id": "1f",
          "name": "壁炉交谊厅",
          "description": "铺着深蓝织毯的一楼公共起居厅，壁炉火光轻摇，长桌摆着星图册与温热的蜂蜜花茶。",
          "room_role": "living",
          "auto_schedule_excluded": false,
          "room_x": 30,
          "room_y": 52,
          "icon": "sofa",
          "sort_order": 1,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, cozy fantasy academy dormitory lounge interior, warm glowing stone fireplace, plush navy and cream sofas, wooden coffee table with ceramic teapot and open star charts, tall arched window overlooking starry dusk sky, anime background art, no text, no watermark"
        },
        {
          "id": "dorm_pantry",
          "floor_id": "1f",
          "name": "星茶茶水间",
          "description": "整洁雅致的小型茶水与简餐间，架上排着玻璃花草茶罐、黄铜手冲壶与现烤司康点心盘。",
          "room_role": "kitchen",
          "auto_schedule_excluded": false,
          "room_x": 72,
          "room_y": 52,
          "icon": "utensils",
          "sort_order": 2,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, cozy academy dormitory tea pantry interior, warm wooden shelves with glass herbal tea jars, antique brass kettle, pastel porcelain teacups, plate of scones on wooden counter, soft lantern glow, anime background art, no text, no watermark"
        },
        {
          "id": "dorm_my_room",
          "floor_id": "2f",
          "name": "我的寝室",
          "description": "属于你自己的二楼独立寝室，靠窗放着实木书桌、黄铜台灯与小型望远镜，宁静而自在。",
          "room_role": "user_bedroom",
          "auto_schedule_excluded": false,
          "room_x": 24,
          "room_y": 46,
          "icon": "bed",
          "sort_order": 3,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, cozy quiet academy student bedroom interior, neat single bed with midnight-blue and cream linen, oak study desk beside arched window facing starry sky, warm brass desk lamp, small brass telescope, bookshelf, anime background art, no text, no watermark"
        },
        {
          "id": "dorm_room_a",
          "floor_id": "2f",
          "name": "东翼寝室",
          "description": "朝向日出山谷的二楼独立寝室，米金帷幔轻垂，书案上摊着天文笔记与干花标本。",
          "room_role": "char_bedroom",
          "auto_schedule_excluded": false,
          "room_x": 54,
          "room_y": 34,
          "icon": "bed-double",
          "sort_order": 4,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, warm elegant academy bedroom interior facing morning valley, cream and soft gold curtains, neat bed with embroidered quilt, wooden writing desk with dried flowers and inkwell, warm sunlight, anime background art, no text, no watermark"
        },
        {
          "id": "dorm_room_b",
          "floor_id": "2f",
          "name": "西翼寝室",
          "description": "面向观测塔钟楼的二楼独立寝室，窗台摆着星光玻璃瓶与绿植，书架堆满古籍与乐谱。",
          "room_role": "char_bedroom",
          "auto_schedule_excluded": false,
          "room_x": 76,
          "room_y": 64,
          "icon": "bed-double",
          "sort_order": 5,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, serene refined academy bedroom interior overlooking distant clocktower, soft lavender-blue and ivory bedding, tall wooden bookshelf, glowing starlight glass jars on windowsill, cozy reading armchair, anime background art, no text, no watermark"
        }
      ]
    },
    {
      "id": "celestial_observatory",
      "name": "天球观测塔",
      "description": "学院最高的青铜穹顶高塔，一层陈列巨型浑天仪与星图桌，地下还藏有一间鲜为人知的封存档案密室。",
      "category": "academy",
      "map_x": 74,
      "map_y": 28,
      "icon": "sparkles",
      "sort_order": 2,
      "enabled": true,
      "cover_asset": null,
      "cover_prompt": "no humans, masterpiece, best quality, grand fantasy astronomical observatory tower with ornate brass dome and glowing stained-glass windows under starry twilight sky, anime background art, no text, no watermark",
      "floors": [
        {
          "id": "1f",
          "name": "一楼 · 观星穹顶",
          "sort_order": 1,
          "floorplan_asset": null,
          "floorplan_prompt": "no humans, 2D top-down architectural cutaway floorplan of a circular brass-and-stone astronomical observatory hall, central armillary sphere, curved bookshelves and star-chart reading tables, painterly illustration, no text, no labels, no ui"
        },
        {
          "id": "b1",
          "name": "地下室 · 星轨秘库",
          "sort_order": 2,
          "floorplan_asset": null,
          "floorplan_prompt": "no humans, 2D top-down architectural cutaway floorplan of a secret subterranean stone archive vault beneath an observatory, spiral stone staircase, softly glowing crystal lanterns and ancient scroll alcoves, painterly illustration, no text, no labels, no ui"
        }
      ],
      "rooms": [
        {
          "id": "obs_dome",
          "floor_id": "1f",
          "name": "穹顶观星台",
          "description": "半敞开的黄铜拱顶观测大厅，巨型折射望远镜正对深蓝天幕，木桌上散落着星轨罗盘与羊皮星图。",
          "room_role": "public",
          "auto_schedule_excluded": false,
          "room_x": 50,
          "room_y": 50,
          "icon": "sparkles",
          "sort_order": 1,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, breathtaking fantasy observatory dome interior, ornate brass refracting telescope aimed at starry night sky through open dome slit, floating golden dust motes, mahogany star-chart tables, warm candlelit lanterns, anime background art, no text, no watermark"
        },
        {
          "id": "obs_vault",
          "floor_id": "b1",
          "name": "封存星轨档案室",
          "description": "藏在旋转石阶尽头的静谧地下档案室，封存着百年前的初代观星手札与微光星晶。",
          "room_role": "private_excluded",
          "auto_schedule_excluded": true,
          "room_x": 50,
          "room_y": 50,
          "icon": "key-round",
          "sort_order": 2,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, quiet secret subterranean stone archive room beneath a fantasy observatory, tall ancient timber scroll shelves, softly glowing blue-gold star crystals in brass cages, serene mysterious atmosphere, anime background art, no text, no watermark"
        }
      ]
    },
    {
      "id": "courtyard_tea_pavilion",
      "name": "钟楼庭院茶亭",
      "description": "位于学院中轴线的开阔石砌庭院，银铃喷泉水声潺潺，一侧紫藤花架下设有露天茶座。",
      "category": "outdoor",
      "map_x": 52,
      "map_y": 74,
      "icon": "trees",
      "sort_order": 3,
      "enabled": true,
      "cover_asset": null,
      "cover_prompt": "no humans, masterpiece, best quality, peaceful stone academy courtyard with ornate silver water fountain, blooming purple wisteria arbor, warm evening lanterns, anime background art, no text, no watermark",
      "floors": [
        {
          "id": "1f",
          "name": "庭院全景",
          "sort_order": 1,
          "floorplan_asset": null,
          "floorplan_prompt": "no humans, 2D top-down architectural courtyard garden map, cobblestone paths, left side round marble fountain with benches, right side wooden wisteria tea pavilion surrounded by manicured hedges, painterly illustration, no text, no labels, no ui"
        }
      ],
      "rooms": [
        {
          "id": "courtyard_fountain",
          "floor_id": "1f",
          "name": "银铃喷泉广场",
          "description": "庭院中央的雕花喷泉广场，清泉叮咚作响，长椅周围飘着淡淡桂花与夜风气息。",
          "room_role": "public",
          "auto_schedule_excluded": false,
          "room_x": 30,
          "room_y": 52,
          "icon": "waves",
          "sort_order": 1,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, peaceful fantasy academy stone plaza with ornate silver water fountain sparkling in late afternoon light, carved wooden benches, blooming trees and distant clocktower, anime background art, no text, no watermark"
        },
        {
          "id": "courtyard_arbor",
          "floor_id": "1f",
          "name": "紫藤茶亭",
          "description": "垂满淡紫花穗的木质凉亭，白瓷茶具与风铃轻响，是午后歇脚与傍晚赏星的好去处。",
          "room_role": "public",
          "auto_schedule_excluded": false,
          "room_x": 72,
          "room_y": 52,
          "icon": "cup-soda",
          "sort_order": 2,
          "enabled": true,
          "bg_asset": null,
          "bg_prompt": "no humans, masterpiece, best quality, serene outdoor wooden tea pavilion draped in blooming purple wisteria vines, white porcelain tea set on a round timber table, warm glowing hanging lanterns, golden dusk light filtering through petals, anime background art, no text, no watermark"
        }
      ]
    }
  ],
  "worldbook_entries": [
    {
      "name": "星轨学院日常作息与星铃",
      "content": "学院钟楼每日在晨八点、正午、日落与夜十点敲响四次柔和星铃。日落星铃响起时，庭院与石板路上的星晶提灯会自动亮起微暖金光；夜十点后宿舍楼进入静谧时段，大家通常回到各自寝室休息或在一楼交谊厅小声夜话。",
      "enabled": true,
      "trigger_mode": "constant",
      "keywords": [],
      "priority": 100
    },
    {
      "name": "天球观测塔的星图借阅规矩",
      "content": "穹顶观星台的古星图与折射望远镜对所有研修生开放，只需在木桌登记即可夜间使用；但通往地下封存星轨档案室的石门平日紧闭，只有持有黄铜钥匙并受邀同行时才会开启。",
      "enabled": true,
      "trigger_mode": "keyword",
      "keywords": ["观测塔", "星图", "望远镜", "档案室"],
      "priority": 90,
      "scope_place_id": "celestial_observatory"
    }
  ]
}
```

---

## 七、开箱即用 · 复制给外部 Agent 的提示词模板

直接复制下方整个代码块，粘贴发送给 **Claude / ChatGPT / Cursor / Antigravity** 等任意外部 Agent 即可。Agent 会先询问你的世界观与角色偏好，再严格按照规范生成**可直接导入、零修改即可运行**的世界地图包：

````markdown
请你作为「潮汐小镇 · Tide Town」的世界观与地图包架构师，帮我设计并生成一套 100% 符合 `tide-town-world-pack`（`schema_version: 1`）规范的世界地图包，让我生成完就能直接导入游玩。

### 第一步：先问我需求，不要直接盲猜
在动手生成 JSON / ZIP 之前，请先用简洁清单向我确认以下 5 个问题（允许我一句话概括或直接让你自由发挥）：
1. **世界观题材与氛围**：例如海滨小镇、星轨学园、赛博夜城、古风客栈、哥特庄园、现代合租公寓等，整体偏日常治愈还是悬疑奇幻？
2. **主角与同伴的居住关系**：大家是否同住一处主居所（如独栋别墅 / 宿舍楼 / 客栈），需要预留几间角色独立卧室？
3. **标志性外出场所**：除了住处外，希望包含哪 2~5 个有代表性的日常场所（以及是否需要 1 处秘密空间，如地下室/密室）？
4. **视觉皮肤偏好**：从以下 5 套内置皮肤中选 1 套（或由你匹配）：
   - `warm_paper`（暖纸绘本）
   - `cyber_neon`（赛博霓虹）
   - `ink_wash`（水墨国风）
   - `starry_academy`（星轨学院）
   - `gothic_crimson`（哥特绯红）
5. **交付方式**：只需要纯 `.json` 地图包（零图自动降级为通用简图 SVG，立即可玩且带完整英文生图提示词），还是同时产出底图并打包成 `.zip`（`manifest.json` + `assets/*`）？如果你所在环境有终端/网络权限，也可以问我是否要直接连接我的本机服务帮你预检并导入。

### 第二步：严格遵守以下技术协议（零容错）
1. **顶层必填字段**：
   - `"format": "tide-town-world-pack"`
   - `"schema_version": 1`
   - 包含 `world`、`overview`、`places`（≥1 个启用场所且总计 ≥1 间启用房间）、`worldbook_entries`（2~4 条精炼世界书词条）。
2. **`world` 约束**：
   - `id` 为英文安全 slug（`^[A-Za-z0-9_-]{1,64}$`，**不得包含连续双下划线 `__`**，禁止使用 `tide_town`）；
   - `badge_char` 为 1 个代表汉字或字母；
   - `theme_key` 严格限定为 `warm_paper | cyber_neon | ink_wash | starry_academy | gothic_crimson` 之一；
   - `world_prompt` 用中文写清世界背景、氛围基调与生活日常规则，**严格控制在 300~1000 字**（适配默认 1200 字静态提示词槽位，不被截断）；
   - `home_place_id` 必须等于主居所的 `place.id`；`default_spawn_room_id` 必须指向一间启用的公共起居房间（推荐 `room_role: "living"`）；`user_bedroom_room_id` 必须指向 `room_role: "user_bedroom"` 的房间。
3. **`places[]` / `floors[]` / `rooms[]` 约束**：
   - 全部 `place.id`、`room.id` 符合 `^[A-Za-z0-9_-]{1,64}$`，`floor.id` 符合 `^[a-z0-9_-]{1,24}$`（遵循 `1f` / `2f` / `b1` 命名以支持楼层漫游高度识别）；
   - 每个 `room.floor_id` 必须严格存在于所属 `place.floors[].id` 中；
   - `category` 推荐取 `residential | commercial | outdoor | public | academy | fantasy | scifi | landmark | secret | custom`；
   - 坐标 `map_x`/`map_y` 与同层 `room_x`/`room_y` 必须在 `16 ~ 84` 范围内均匀错开，互相留出间距避免前端卡片重叠；
   - `icon` 使用标准 Lucide 图标名（如 `home`, `sofa`, `utensils`, `bath`, `bed`, `bed-double`, `coffee`, `book-open`, `trees`, `sparkles`, `compass`, `key-round` 等）；
   - `room_role` 严格限定为以下 8 选 1：`general | living | kitchen | bath | user_bedroom | char_bedroom | public | private_excluded`；
   - 主居所内必须至少包含：1 间 `living`、1 间 `user_bedroom` 以及按我需求数量（至少 2 间）的 `char_bedroom`；秘密空间请设 `room_role: "private_excluded"` 且 `auto_schedule_excluded: true`。
4. **英文生图提示词硬规范（所有 `*_prompt` 必守）**：
   - `visual_style_prompt`、`map_negative_prompt`、`overview.day_prompt`、`overview.night_prompt`、`cover_prompt`、`floorplan_prompt`、`bg_prompt` **必须全部使用纯英文**；
   - **绝对禁止人物、人影、文字、路牌、水印、指南针、地图图例与 UI 边框**：每条正向提示词以 `no humans,` 开头并在末尾强调 `no text, no labels, no watermark, no ui`；
   - **构图规格**：
     - `overview` 总览图按 `1344×768`（16:9 鸟瞰俯视 diorama）构图，明确描述各主要建筑在画面中的方位（与 `map_x`/`map_y` 大致呼应）且周围留有草地/街道留白；
     - `floorplan_prompt` 按 `1344×768` 写 `2D top-down architectural cutaway floorplan`，描述各房间相对方位（与 `room_x`/`room_y` 一致）；
     - `bg_prompt` 按 `1216×832` 横向室内/场景氛围图描述。
   - 若打包为 `.zip`：`manifest.json` 放根目录，图片放 `assets/`（PNG/JPEG/WEBP/GIF，单图 ≤15MB，总文件 ≤60，解压总大小 ≤64MiB，严禁 `..` 路径）。
5. **输出与验收交付**：
   - 输出前请你自行逐项核对 JSON 合法性、全部 ID 引用一致性、枚举值合法性与坐标不重叠；
   - 生成完整的 `<world_id>.json`（或 `.zip`）文件；
   - 如果我提供了本机服务地址与登录密码，请按以下 3 步先拉取 `GET /api/worlds/schema` 校验，再调用 `POST /api/worlds/import?dry_run=true` 预检（如有 `errors` 自动修复直到 `valid: true`），最后经我确认后调用 `POST /api/worlds/import?activate=true` 导入并激活；
   - 如果采用手动导入，请给我清晰的文件保存名，并提醒我在 Web 端 **「设置 → 世界与地图 → 创建新世界 → 导入地图包」** 上传，或附上可直接运行的 `curl` 预检与导入命令（占位地址用 `http://127.0.0.1:8410`，密码用 `<YOUR_PASSWORD>`）。
````

---

## 八、常见校验错误自查表（供 Agent 自动修复）

当 `POST /api/worlds/import?dry_run=true` 返回 `valid: false` 时，可对照下表快速修正：

| 常见错误路径 / 现象 | 原因与修复方法 |
|---|---|
| `format` / `schema_version` 报错 | 确认顶层严格为 `"format": "tide-town-world-pack"` 且 `"schema_version": 1`（数字类型而非字符串） |
| `world.id` 非法 | 须满足 `^[A-Za-z0-9_-]{1,64}$`，**不得包含连续双下划线 `__`**，且不可与内置 `tide_town` 重名 |
| `world.theme_key` 非法 | 仅允许 `warm_paper`、`cyber_neon`、`ink_wash`、`starry_academy`、`gothic_crimson` 五选一 |
| `places[i].rooms[j].floor_id` 不存在 | 检查该房间引用的 `floor_id` 是否已在同场所 `places[i].floors[]` 中声明，且符合 `^[a-z0-9_-]{1,24}$` |
| `places[i].rooms[j].room_role` 非法 | 仅允许 `general`、`living`、`kitchen`、`bath`、`user_bedroom`、`char_bedroom`、`public`、`private_excluded` |
| `world.default_spawn_room_id` / `home_place_id` / `user_bedroom_room_id` 悬空 | 指针必须命中包内真实存在的对应 ID，且 `default_spawn_room_id` 须指向 `enabled: true` 的房间 |
| ZIP 导入提示路径或文件数超限 | 确认 `manifest.json` 位于 ZIP 根路径、所有图片引用相对路径不含 `..` 或 `/` 开头、单图 `≤ 15MB`、总文件 `≤ 60` 且解压总大小 `≤ 64MiB` |
| 图片校验报格式不合法 | 后端按文件头 magic bytes 识别，请确保为真实 PNG / JPEG / WEBP / GIF 二进制，勿将 HTML 错误页或 SVG 改后缀伪装成 PNG |
