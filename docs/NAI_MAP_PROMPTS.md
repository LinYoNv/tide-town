# 潮汐小镇 · Tide Town（v1.0.0）— NAI 手绘地图与房间背景生图提示词手册

> **用途**：参考本手册规格与提示词，使用 NovelAI（NAI）或同类日系水彩手绘模型生成 **风格 A（温馨日系水彩手绘平面风）** 的 L1 小镇总览底图（必选 1 张）及可选的 12 间房间氛围背景图（`v1.0.0` 亦支持在网页端为 L2 建筑自定义新增楼层如 `2F` / 地下室 `B1` 并上传独立楼层平面底图）。
> **安全约定**：本文档零密钥、零接口凭据，仅含画风规格、构图坐标与英文 Prompt。

---

## 一、全局画风与参数基线（所有图片统一遵守）

| 项目 | 推荐规格 | 说明 |
|---|---|---|
| **目标风格** | **风格 A：温馨日系水彩 + 彩铅绘本风** | 温暖米白/鼠尾草绿/陶土暖橙色调，轻柔日光、微纸纹、治愈通透 |
| **推荐模型** | `nai-diffusion-4-5-full`（或 NAI v4 / 任意日系水彩手绘模型） | 下方提示词同时兼容 NAI v4.5 与通用标签语法 |
| **分辨率** | **总览底图**：`1344 × 768`（16:9 最佳）或 `1216 × 832`（3:2 最稳）<br>**房间背景图**：`1216 × 832` 或 `1344 × 768` | 横图，适配桌面 16:9 与手机 16:10 全景展示 |
| **采样参数** | Steps `28` · CFG `5.0 ~ 5.5` · Sampler `Euler Ancestral`（或 `DPM++ 2M SDE`） | 保持柔和笔触，避免过锐过饱和 |
| **硬禁区（所有图必守）** | **绝对禁止出现人物（`no humans`）**<br>**绝对禁止出现文字、路牌字、水印、指南针、网格线、地图图例、UI 边框** | 角色头像与地点卡片由前端动态叠放，画面保持纯净手绘场景 |

### 通用负向提示词（UC / Negative Prompt，全部图片共用）
```text
humans, girl, boy, character, people, person, crowd, animal person, text, letters, kanji, english text, watermark, signature, logo, label, signpost text, map legend, compass rose, grid lines, ui, hud, frame, border, dark, gloomy, horror, realistic photo, photorealistic, 3d render, cg, cluttered, noisy, lowres, bad quality, worst quality, blurry, deformed buildings, modern skyscrapers, cars, traffic, neon lights
```

---

## 二、必选主力（1 张）：小镇总览手绘俯视底图

- **建议保存文件名**：`town-overview-afternoon.png`
- **前端自动适配说明**：前端已内置 4 档天色氛围光影叠加，只需 **1 张午后暖阳主底图** 即可自然兼容清晨 / 午后 / 黄昏 / 深夜视图。

### 四象限布局对齐图（方便前端地点卡片避让建筑主体）
```text
┌───────────────────────────────────────────────────────────┐
│  [左上] 主角的家 (home)            [右上] 街角咖啡馆 (cafe)  │
│  红瓦白墙二层小独栋 + 小院          蓝灰屋顶 + 暖橘色遮阳棚   │
│         (周围留温和草地留白)              (周围留温和草地)   │
│  ~~~~~~~~~~~~ 浅蓝色蜿蜒小河 + 中央小木桥 ~~~~~~~~~~~~~~~  │
│  [左下] 小镇书店 (bookstore)       [右下] 中心公园 (park)   │
│  暖木色屋顶 + 二楼小露台            清澈小圆湖 + 木长椅绿树  │
└───────────────────────────────────────────────────────────┘
```

### Positive Prompt（NAI v4.5 增强版，推荐优先使用）
```text
no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, 1.1::storybook illustration::, cozy Japanese countryside town map, gentle bird's-eye view, slightly tilted top-down diorama landscape, hand-painted watercolor and colored pencil illustration, soft sunlit afternoon, pastel cream and sage green palette, clean open composition with generous grassy breathing room around each building, a gentle light-blue winding river flowing horizontally across the middle with a small wooden footbridge, cream cobblestone paths connecting four distinct landmarks: a cozy two-story cream house with terracotta red roof and small garden in the upper left, a charming corner cafe with slate-blue roof and warm orange awning in the upper right, a quiet wooden-roof bookstore with a tiny second-floor terrace in the lower left, and a peaceful park with a clear round pond, wooden bench, and lush green trees in the lower right, fluffy rounded trees, soft warm shadows, delicate watercolor paper texture, peaceful healing atmosphere
```

### Positive Prompt（标准通用版，若 v4.5 权重语法过重时改用此版）
```text
no humans, masterpiece, best quality, very aesthetic, cozy Japanese countryside town map, gentle bird's-eye view, top-down village diorama, hand-painted watercolor and colored pencil illustration, warm storybook style, ghibli-inspired, soft sunlit afternoon, pastel cream and sage green palette, open grassy margins around buildings, a gentle light-blue winding river flowing horizontally across the middle with a small wooden footbridge, cream paths connecting four landmarks: a cozy two-story white house with terracotta red roof in the upper left, a charming corner cafe with blue-grey roof and orange awning in the upper right, a quiet brown wooden bookstore with small second-floor terrace in the lower left, and a peaceful park with a clear round pond, wooden bench, and green trees in the lower right, soft shadows, paper texture, serene healing mood
```

### （可选）深夜手绘版变体：`town-overview-night.png`
如果希望深夜模式也使用独立手绘夜景图（而非午后图叠暗色光影），可用以下提示词（如支持 i2i，用上面选中的午后底图做 `strength 0.45~0.55` 效果最一致）：
```text
no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, cozy Japanese countryside town map at quiet starry night, crescent moon and tiny warm stars in deep indigo-navy sky, gentle bird's-eye view top-down diorama, hand-painted storybook illustration, warm golden glowing windows on a red-roof two-story house in the upper left, warm amber lights inside a corner cafe in the upper right, soft lamp glow from a wooden bookstore in the lower left, and a peaceful moonlight park pond with one warm glowing street lamp in the lower right, winding dark-blue river with small wooden footbridge, cozy serene night atmosphere
```

---

## 三、可选加餐：12 间房间氛围背景图（按需挑选生成）

> 全部使用横图 `1216 × 832`（或 `1344 × 768`）与第一章的通用负向提示词；生成后按对应文件名命名即可一键挂入各房间。

### 1. 主角的家（`home` · 6 间）

| 房间 | 文件名 | Positive Prompt |
|---|---|---|
| **客厅** | `room_home_living.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, cozy sunlit Japanese living room interior, warm afternoon sunlight streaming through floor-to-ceiling window overlooking green trees, soft beige fabric sofa, natural oak coffee table with ceramic teapot and open book, potted indoor plants, warm wooden floor, hand-painted anime background art, soft pastel tones, peaceful healing atmosphere` |
| **厨房** | `room_home_kitchen.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, cozy tidy Japanese open kitchen interior, clean wooden countertop, kettle, ceramic mugs, glass spice jars, soft sunlit window with lace curtain, warm cream tiles, fresh herbs in small pot, hand-painted anime background art, pastel warm tones, serene homey mood` |
| **浴室** | `room_home_bath.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, clean peaceful Japanese bathroom interior, warm cream tiles, wooden bath stool and hinoki bucket, soft diffused light through frosted window, folded pastel towels, light steam atmosphere, small eucalyptus sprig in glass vase, hand-painted anime background art, calm healing mood` |
| **我的卧室** | `room_home_my_bedroom.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, cozy minimalist Japanese bedroom interior, neat single bed with soft sage-green linen bedding, wooden study desk beside sunlit window overlooking town trees, warm desk lamp, small bookshelf, hand-painted anime background art, calm comfortable atmosphere` |
| **角色 A 的卧室** | `room_home_char_a_bedroom.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, warm gentle young woman's Japanese bedroom interior, soft dusty-rose and cream bedding, lace window curtain glowing in afternoon sun, wooden vanity desk with dried flowers and notebooks, cozy rug, hand-painted anime background art, delicate tender atmosphere` |
| **角色 B 的卧室** | `room_home_char_b_bedroom.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, serene tidy Japanese bedroom interior facing a small garden, warm honey-ochre and cream linen bedding, wooden bookshelf stacked with novels, small potted succulents on sunlit windowsill, cozy reading chair, hand-painted anime background art, quiet refined atmosphere` |

### 2. 街角咖啡馆（`cafe` · 2 间）

| 房间 | 文件名 | Positive Prompt |
|---|---|---|
| **吧台座位** | `room_cafe_bar.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, cozy small town cafe counter interior, polished espresso machine, pour-over coffee drippers, high wooden bar stools, glass jars of roasted coffee beans, warm pendant lights, soft afternoon glow, hand-painted anime background art, aromatic healing mood` |
| **窗边卡座** | `room_cafe_window.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, cozy corner cafe interior beside large street-facing window, warm oak booth table with latte cup and butter toast on ceramic plate, slanted golden afternoon sunlight, hanging warm lamps, peaceful quiet town street outside window, hand-painted anime background art` |

### 3. 中心公园（`park` · 2 间）

| 房间 | 文件名 | Positive Prompt |
|---|---|---|
| **湖边长椅** | `room_park_lake.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, peaceful small town park lakeside wooden bench under dappled sycamore tree shade, sparkling gentle lake water with soft ripples, light breeze, distant soft green hills, warm sunlit afternoon sky, hand-painted anime background art, serene healing atmosphere` |
| **树荫步道** | `room_park_path.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, tranquil small town park cobblestone walkway lined with lush green sycamore trees, dappled sunlight filtering through leaves, wooden railings and soft grass borders, warm peaceful afternoon, hand-painted anime background art, gentle strolling mood` |

### 4. 小镇书店（`bookstore` · 2 间）

| 房间 | 文件名 | Positive Prompt |
|---|---|---|
| **静读区** | `room_bookstore_reading.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, quiet independent small town wooden bookstore reading corner, tall warm oak bookshelves filled with colorful books, cozy cushioned reading chair, warm brass reading lamp, soft afternoon sunbeams through window, hand-painted anime background art, nostalgic peaceful mood` |
| **二楼露台** | `room_bookstore_terrace.png` | `no humans, masterpiece, best quality, very aesthetic, 1.1::watercolor (medium)::, charming second-floor open wooden terrace of a small town bookstore, two rattan chairs and a small round table with tea cups and open book, potted ivy along railing, overlooking peaceful Japanese countryside town rooftops and trees under warm afternoon sky, hand-painted anime background art` |

---

## 四、出图自检清单与接入方式

### 选图自检（满足 4 条即可采用）
1. **零人物**：画面中没有意外冒出来的小人、剪影或人脸；
2. **零乱码文字**：招牌、天空、角落无奇怪英文/伪汉字/水印/指南针；
3. **构图对齐**：总览图的 4 处地点大致分布在左上（家）、右上（咖啡馆）、左下（书店）、右下（公园湖），且建筑旁侧留有温和草地空位供前端悬浮卡片落脚；
4. **色调和谐**：整体偏柔和米白/嫩绿/暖陶土，没有过暗或高饱和刺眼色块。

### 生成后的接入方式（任选其一）
- **方式 A（网页上传，推荐）**：启动服务后，在网页主页「小镇地图」右上角点击 **「换自定义底图」** 上传 L1 总览底图，并点击 **「微调坐标」** 拖拽各建筑地点卡片保存 `(map_x, map_y)` 坐标；点进建筑 L2 户型视图后，可直接管理多楼层（如 `1F` / `2F` / `B1` 秘密空间）、上传每层楼层平面底图或单间氛围背景图。
- **方式 B（服务端目录放置）**：将生成的图片按上表文件名放入后端持久化数据目录的 `${RP_TOWN_DATA_DIR}/map-assets/`（默认 `<repo>/data/map-assets/`）下，随后在网页端确认底图生效与地点坐标对齐。

