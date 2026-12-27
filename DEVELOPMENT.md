# 角色认知插件开发文档

## 架构概述

本插件采用模块化架构，将不同功能拆分为独立的模块，便于维护和扩展。

```
astrbot_plugin_self_recognition/
├── main.py                    # 插件主入口
├── modules/                   # 功能模块目录
│   ├── __init__.py           # 模块导出
│   ├── milvus_manager.py     # Milvus 数据库管理
│   ├── image_processor.py    # 图片处理和特征提取
│   ├── recognizer.py         # 角色识别器（分组检索 + 多原型校验 + 匹配后强化）
│   ├── vision_router.py      # 多模态检测与视觉提供商路由
│   ├── prompt_anchor.py      # 视觉锚定提示词与回复格式守卫
│   ├── self_recognition.py   # 认识自己功能
│   ├── character_recognition.py  # 认识角色功能
│   └── web_api.py            # WebUI 后端 API
├── pages/                     # AstrBot 插件 Pages
│   └── characters/           # 角色管理页面
│       ├── index.html
│       ├── app.js
│       └── style.css
├── _conf_schema.json         # 插件配置模式
└── metadata.yaml             # 插件元数据
```

> 运行时临时图片存放在 AstrBot 数据目录 `data/plugin_data/astrbot_plugin_self_recognition/temp`，
> 不写入插件自身目录（插件更新/重装时插件目录会被整体替换）。

## 模块说明

### 1. MilvusManager (`milvus_manager.py`)

负责 Milvus 向量数据库的连接、管理和操作。

**生命周期与异步模型（v3.0.3 起）：**
- `__init__` 只保存配置与初始化状态，**不做任何 Milvus 网络连接**；插件 `main.py` 的 `async def initialize(self)` 调用 `await self.milvus_manager.initialize()` 完成首次连接与集合初始化
- `pymilvus` 的 `connections` / `Collection` 是同步 ORM 客户端，所有 `connect` / `has_collection` / `load` / `search` / `query` / `insert` / `flush` / `delete` / `disconnect` 调用都只写在 `_xxx_sync` 同步辅助方法里，由 `async` 方法通过 `await asyncio.to_thread(...)` 在线程池执行，禁止在 `async def` 中直接调用
- 集合通过 `_load_collection_sync()` 在首次使用时加载一次（`_collection_loaded` 标记），不在每次检索前重复 `load()`
- 连接检查与自动重连统一用 `await self._ensure_milvus_connected_async()`（内部加 `asyncio.Lock` 并在 `to_thread` 中执行 `_ensure_milvus_connected_sync()`），Milvus 启动时不可达不阻塞插件加载，恢复后按需自动重连
- 插件卸载时在 `terminate()` 中调用 `await self.milvus_manager.disconnect_async()`

**主要功能：**
- Milvus 数据库连接和认证
- 向量集合的创建和管理
- 向量的存储和检索
- 按角色分组的原型检索与原型管理

> v3.0.0 起不再维护颜色特征缓存（`color_features_cache` / `update_color_cache` / `get_color_cache` 已移除），颜色特征改为正则即时解析。

**关键方法：**
```python
# 初始化 Milvus 连接（由插件 async initialize() 调用）
await milvus_manager.initialize()

# 卸载时断开连接（由插件 async terminate() 调用）
await milvus_manager.disconnect_async()

# 添加记忆（内部调用向量模型计算向量）
await milvus_manager.add_memory(
    text="特征描述",
    session_id="会话ID",
    character_type="self",  # 或 "character"
    character_name="角色名"  # 仅角色类型需要
)

# 使用已算好的向量直接写入（识别热路径强化时使用，不再调用向量模型）
await milvus_manager.add_memory_with_embedding(
    text="特征描述",
    embedding=query_vec,
    session_id="会话ID",
    character_type="self",
    character_name="角色名",
    persona_id="",
    flush=False,  # 热路径可关闭 flush，写入仍可被检索
)

# 按角色分组检索（同一角色只占一个候选名额；服务端不支持分组时自动退回普通检索）
groups = await milvus_manager.search_grouped(
    query_vec=query_vec,
    session_id="会话ID",
    max_groups=8,
    group_size=3,
)
# -> [{"character_type", "character_name", "best_score", "prototypes": [...]}]，按 best_score 降序

# 查询某个角色（或"自己"）的全部原型，按时间升序
prototypes = await milvus_manager.query_prototypes(
    session_id="会话ID",
    character_type="self",
    character_name="",       # self 传空字符串
    with_embedding=True      # 去重 / 强化判断需要向量
)

# 批量删除（flush=False 供识别热路径替换最早原型）
await milvus_manager.delete_memories([1, 2], flush=False)

# 底层工具方法：search_memory / query_memories 仍保留可用，
# 但主识别流程已不再调用（主流程走 search_grouped）
memories = await milvus_manager.search_memory(
    query_text="查询文本",
    session_id="会话ID",
    character_type="self",  # 可选过滤
    top_k=3
)
```

### 2. ImageProcessor (`image_processor.py`)

负责图片处理、视觉模型调用和特征提取。

**主要功能：**
- 图片数据解析和转换
- 调用视觉模型分析图片
- 提取角色特征（发色、眼白、眼瞳、种族特征等）
- 正则解析结构化特征文本，计算颜色相似度和特征相似度

**关键方法：**
```python
# 分析自己的形象（统一走 analyze_image_for_recognition）
feature_desc = await image_processor.analyze_self_image(img_base64)

# 分析角色形象
feature_desc = await image_processor.analyze_character_image(img_base64, "角色名")

# 统一的特征提取入口（无人物时返回"无人物"）
feature_desc = await image_processor.analyze_image_for_recognition(img_base64, provider_id=...)

# 检测图片是否有人物（可选辅助方法，主流程已不调用）
has_person = await image_processor.check_if_image_has_person(img_base64)

# 正则解析结构化特征文本（v3.0.0+ 主流程使用，不调用模型）
colors = parse_color_features_from_text(feature_desc)
# -> {"hair_color", "eye_white_color", "eye_pupil_color", "racial_features"}

# 提取完整特征：优先返回正则结果，拿不到标签时才回退模型
features = await image_processor.extract_color_features(feature_desc, provider_id=...)

# 计算颜色相似度（支持异色瞳/渐变/挑染等多色描述）
similarity = image_processor.calculate_color_similarity("橙黄色（接近琥珀色）", "琥珀色")

# 计算种族特征相似度
similarity = image_processor.calculate_feature_similarity("猫耳,尾巴", "猫耳")
```

### 3. VisionRouter (`vision_router.py`)

负责判断主模型（当前会话使用的聊天模型）是否支持多模态，并决定由谁完成图像识别。

**核心逻辑：**
- `provider_supports_image(provider)`：读取 Provider 的 `provider_config["modalities"]`，判断是否包含 `image`。未配置模态（`None` 或 `[]`）时按 AstrBot 约定视为支持，与核心 `_provider_supports_modality` 保持一致
- `get_main_model_info(context, umo)`：返回 `(主模型ID, 是否支持图片输入)`
- `resolve_vision_provider_id(context, umo, configured_provider_id, prefer_main_model)`：优先返回多模态主模型 ID，否则回退到配置的视觉模型

**为什么需要它：**

主模型支持多模态时，插件不再把图片"转发"给独立的视觉模型做文字转述，而是直接把图片作为视觉输入交给主模型，识别与回复都由主模型完成；只有当主模型不支持多模态（或关闭 `prefer_main_model_vision`）时，才使用配置的视觉模型转述画面。

### 4. PromptAnchor (`prompt_anchor.py`)

统一构建"视觉锚定"提示词，并提供回复格式守卫。

**锚定格式：**
- 【视觉锚定】：声明模型"亲眼看到"了画面（多模态直连时声明图片已作为视觉输入提供），把画面定义成模型自身的见闻，而不是用户发来的消息
- 【回复锚定】：5 条不可违反的规则，约束第一人称视角、人设与长度一致、禁止出现"图片/照片/截图"、禁止复述画面描述与特征标签

**回复格式守卫：**

`enforce_anchored_reply()` 检查模型回复是否违反锚定格式（元信息词汇 / 特征标签 / 过长），违规时自动重写一次；重写后仍违规则做确定性清理（删除违规句子），保证不把违规内容直接发给用户。

**关键方法：**
```python
# 构建锚定提示词（multimodal=True 表示主模型直接看图，不做文字转述）
prompt = build_vision_prompt(
    observation="银发紫瞳的双马尾少女",
    subject_line="画面中的人物就是你自己。",
    user_text="看这个",
    recent_context=ctx,
    multimodal=False,
)

# 检查违规原因，合规返回 None
violation = find_anchor_violation(reply)

# 格式守卫：违规时重写 / 清理（第 4 个参数是当前对话的 cid，取不到时可传 None）
reply = await enforce_anchored_reply(self.context, provider_id, reply, curr_cid)
```

### 5. CharacterRecognizer (`recognizer.py`)

角色识别器（v3.0.0 新增），把"分组检索 → 多原型颜色校验 → 匹配后强化"整合成一条统一流程，取代原先"先查自己、再查角色"的两次独立检索。构造方式：

```python
recognizer = CharacterRecognizer(context, milvus_manager, image_processor, config)
```

**关键方法：**
```python
# 识别入口：一次向量化 + 一次分组检索，遍历各角色分组的多条原型做颜色校验
# 特征文本表示"无人物"时直接返回 None
result = await recognizer.recognize(
    session_id=session_id,
    feature_desc=feature_desc,
    query_vec=query_vec,            # 可选，已算好时传入避免重复向量化
    current_colors=current_colors,  # 可选，已解析时传入
    provider_id=provider_id,
)
# -> MatchResult | None（character_type / character_name / features / score /
#                         prototype_id / prototype_total / persona_id / verified）

# 匹配后强化：把当前特征作为该角色的新角度写入
written = await recognizer.reinforce(session_id, result, feature_desc, query_vec)

# 教学写入（/认识自己、/认识角色 使用）
outcome = await recognizer.store_prototype(
    session_id=session_id,
    feature_desc=feature_desc,
    character_type="self",
    character_name="",
)
# -> {"ok", "action": "added|updated|replaced|failed", "count", "error"}
```

**内部逻辑：**
- `max_groups = 8`、`group_size = 3`：最多比较 8 个角色分组，每个分组取 3 条原型做校验
- `_pick_match(groups, current_colors)`：按分数顺序遍历分组内的原型，第一个通过发色/眼白/眼瞳/种族校验的原型即算命中，因此同一个角色记住过的任一角度都能代表它
- `_verify_color_features(current, stored, label)`：四重颜色校验（原先在两个 handler 中各有一份，v3.0.0 起统一到这里）
- `_cosine(vec_a, vec_b)`：静态方法，计算两个向量的余弦相似度
- `reinforce()`：与已有原型相似度不低于 `dedupe_similarity_threshold` 时跳过；达到 `max_prototypes_per_character` 时替换最早的一条；复用 `query_vec` 写入且不 flush
- `store_prototype()`：返回 `added`（新增角度）/ `updated`（相同角度覆盖）/ `replaced`（超上限替换最早）/ `failed`

### 6. SelfRecognitionHandler (`self_recognition.py`)

处理"认识自己"的交互与回复生成。识别本身由 `CharacterRecognizer` 完成，本模块只负责教学流程、回复生成与会话历史。

**主要功能：**
- 处理 `/认识自己` 指令的多轮交互流程（每个新角度写入一条原型）
- 生成自我认知回复
- 获取对话上下文，让回复更自然
- 通过 `recognizer.store_prototype()` 完成原型写入（去重与上限替换由识别器负责）

**关键方法：**
```python
# 处理认识自己指令（内部调用 recognizer.store_prototype 写入原型）
async for result in self_handler.handle_teach_self(event):
    yield result

# 生成自我认知回复（self_features 为命中原型的特征描述）
reply = await self_handler.generate_self_response(
    event, img_base64, self_features, user_text
)

# 获取最近对话上下文
context = await self_handler._get_recent_context(event, max_turns=5)

# 获取当前对话的 cid（生成回复与锚定重写都要带上；不能传 unified_msg_origin）
curr_cid = await self_handler._get_conversation_id(event)
```

**构造方式（v3.0.0+）：**
```python
SelfRecognitionHandler(
    context=context,
    milvus_manager=milvus_manager,
    image_processor=image_processor,
    recognizer=recognizer,   # 新增：识别与原型写入统一交给 CharacterRecognizer
)
```

> v3.0.0 起 `process_image_for_self` 与 `_verify_color_features` 已从本模块移除：识别在 `CharacterRecognizer.recognize()`，颜色校验在 `CharacterRecognizer._verify_color_features()`。

**回复生成特点（v3.0.0+）：**
- **多模态直连优先**：主模型支持多模态时把原图作为视觉输入直接交给主模型；主模型不支持多模态时才回退到视觉转述
- **视觉转述**（非多模态）：将视觉模型识别结果以"你看到的画面：..."的方式传入，模拟 AI 亲眼看到场景
- **锚定格式守卫**：`enforce_anchored_reply` 检查回复中的"图片/照片"等字样、特征标签与超长内容，违规时自动重写
- **对话关联**：回复生成与锚定重写都带上当前对话的 cid（由 `_get_conversation_id()` 取得），便于在 AstrBot 侧把模型请求关联到具体对话
- 自动获取最近 5 条对话历史，参照上下文生成回复
- **保留角色设定**：图片分析信息作为用户消息的一部分传入，不覆盖系统提示词
  - LLM 保留原有的角色性格设定和语言风格约束
  - 保持与对话上下文一致的语言风格、格式和回复长度习惯
  - 回复尽量简短（通常1-2句话即可），避免收到图片后产生超长回复
  - 让回复自然融入之前的对话风格中，提供更连贯的对话体验
- 明确要求 LLM 不要提及"图片"、"照片"、"截图"等词汇，就像是自己亲眼看到这个场景一样

### 7. CharacterRecognitionHandler (`character_recognition.py`)

处理"认识角色"的交互、角色列表与回复生成。识别本身由 `CharacterRecognizer` 完成。

**主要功能：**
- 处理 `/认识角色` 指令的多轮交互流程（每个新角度写入一条原型）
- 管理角色列表
- 生成角色认知回复
- 获取对话上下文，让回复更自然
- 通过 `recognizer.store_prototype()` 完成原型写入

**关键方法：**
```python
# 处理认识角色指令（内部调用 recognizer.store_prototype 写入原型）
async for result in character_handler.handle_teach_character(event):
    yield result

# 生成角色认知回复（character_features 为命中原型的特征描述）
reply = await character_handler.generate_character_response(
    event, img_base64, character_name, character_features, user_text
)

# 获取已认识角色列表（v3.0.0+ 显示每个角色的角度数量）
character_list = await character_handler.list_known_characters(event)

# 获取最近对话上下文
context = await character_handler._get_recent_context(event, max_turns=5)

# 获取当前对话的 cid（生成回复与锚定重写都要带上；不能传 unified_msg_origin）
curr_cid = await character_handler._get_conversation_id(event)
```

**构造方式（v3.0.0+）：**
```python
CharacterRecognitionHandler(
    context=context,
    milvus_manager=milvus_manager,
    image_processor=image_processor,
    recognizer=recognizer,   # 新增：识别与原型写入统一交给 CharacterRecognizer
)
```

> v3.0.0 起 `process_image_for_character` 与 `_verify_color_features` 已从本模块移除（识别在 `CharacterRecognizer`）。`/角色列表` 输出形如 `• 能天使（5 个角度）`，并统计角色总数与角度记录总数。

**回复生成特点（v3.0.0+）：**
- **多模态直连优先**：主模型支持多模态时把原图作为视觉输入直接交给主模型；主模型不支持多模态时才回退到视觉转述
- **视觉转述**（非多模态）：将视觉模型识别结果以"你看到的画面：..."的方式传入，模拟 AI 亲眼看到场景
- **锚定格式守卫**：`enforce_anchored_reply` 检查回复中的"图片/照片"等字样、特征标签与超长内容，违规时自动重写
- **对话关联**：回复生成与锚定重写都带上当前对话的 cid（由 `_get_conversation_id()` 取得），便于在 AstrBot 侧把模型请求关联到具体对话
- 自动获取最近 5 条对话历史，参照上下文生成回复
- **保留角色设定**：图片分析信息作为用户消息的一部分传入，不覆盖系统提示词
  - LLM 保留原有的角色性格设定和语言风格约束
  - 保持与对话上下文一致的语言风格、格式和回复长度习惯
  - 回复尽量简短（通常1-2句话即可），避免收到图片后产生超长回复
  - 让回复自然融入之前的对话风格中，提供更连贯的对话体验
- 明确要求 LLM 不要提及"图片"、"照片"、"截图"等词汇，就像是自己亲眼看到这个场景一样
- 针对角色特点生成个性化的自然回复

### 8. CharacterWebAPI (`web_api.py`)

提供 WebUI 角色管理页面的后端接口，在插件初始化时通过 `context.register_web_api()` 注册（旧版本 AstrBot 会自动跳过）。

**路由（均以插件名 `astrbot_plugin_self_recognition` 为前缀）：**

| 方法 | 路由（省略插件名前缀） | 说明 |
|------|------|------|
| GET | `/characters` | 列出角色记录，支持 `session_id` / `character_type` / `keyword` 过滤 |
| GET | `/sessions` | 会话列表及各会话记录数 |
| GET | `/stats` | 概览统计与 Milvus 连接状态 |
| GET | `/config` | 只读的当前插件配置 |
| POST | `/characters/add` | 手动新增角色记录 |
| POST | `/characters/upload` | 上传图片，经模型提取特征后新增/替换记录（参数取 query：`session_id` / `character_type` / `character_name` / `replace_id`） |
| POST | `/characters/upload/<session_id>/<character_type>` | 同上，参数走路径（自身形象） |
| POST | `/characters/upload/<session_id>/<character_type>/<character_name>` | 同上，参数走路径（其他角色） |
| POST | `/characters/update` | 修改角色名或特征描述 |
| POST | `/characters/rename` | 重命名角色 |
| POST | `/characters/delete` | 按 id 批量删除 |

页面侧通过 `window.AstrBotPluginPage` bridge 调用，endpoint 使用不含插件名前缀的相对路径（如 `bridge.apiGet("characters")`）。

> **注意**：bridge 的 `upload()` 不允许 endpoint 携带 query string（Dashboard 会直接拒绝），所以 Page 上传图片时使用上表中的路径参数形式：`bridge.upload("characters/upload/<session_id>/self", file)`；query 参数形式仅供直接 HTTP 调用使用。

`MilvusManager` 为此新增了 `query_all_memories`、`get_memory_by_id`、`delete_memories`、`replace_memory`、`distinct_sessions` 等方法，均不使用向量搜索（`replace_memory` 采用"删除后重新插入"实现，特征描述变化时会重新计算向量）。

`/config` 接口在 v3.0.0 中额外返回 `reinforce_on_match` / `reinforce_min_score` / `dedupe_similarity_threshold` / `max_prototypes_per_character` 四项新配置（页面本身未改动）。

## 数据结构

### Milvus 集合字段

| 字段名 | 类型 | 说明 |
|--------|------|------|
| id | INT64 | 主键（自增） |
| text | VARCHAR(2000) | 特征描述文本 |
| embedding | FLOAT_VECTOR | 向量表示 |
| session_id | VARCHAR(255) | 记忆归属标识，存的是 `unified_msg_origin`（形如 `平台:消息类型:会话`），按用户会话隔离记忆；注意它不是对话 cid |
| persona_id | VARCHAR(255) | 人设ID |
| character_type | VARCHAR(50) | 角色类型（self/character） |
| character_name | VARCHAR(255) | 角色名称 |
| timestamp | INT64 | 时间戳 |

### 特征结构（v2.0.1+）

```python
{
    "hair_color": "银白色",       # 发色
    "eye_white_color": "白色",    # 眼白颜色
    "eye_pupil_color": "紫色",    # 眼瞳/虹膜颜色
    "racial_features": "猫耳,尾巴" # 种族特征（非人类特征）
}
```

**支持识别的种族特征：**
- 耳朵类：猫耳、狗耳、兔耳、狐耳、兽耳
- 角类：龙角、恶魔角、独角
- 尾巴类：尾巴、猫尾、狐尾、兔尾
- 翅膀类：翅膀、天使翼、恶魔翼
- 其他：兽人、人鱼、精灵、妖精

## 配置项

详见 `_conf_schema.json` 文件。

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| vision_provider_id | string | - | 视觉模型提供商ID（主模型不支持多模态时使用） |
| prefer_main_model_vision | bool | true | 主模型支持多模态时直接由主模型识图 |
| embedding_api_key | string | - | 向量模型API Key |
| embedding_api_base | string | - | 向量模型API地址 |
| embedding_model | string | text-embedding-v4 | 向量模型名称 |
| embedding_dim | int | 1024 | 向量维度 |
| milvus_host | string | milvus-standalone | Milvus地址 |
| milvus_port | int | 19530 | Milvus端口 |
| milvus_db_name | string | default | 数据库名称 |
| milvus_token | string | - | Milvus Token |
| milvus_user | string | - | Milvus用户名 |
| milvus_password | string | - | Milvus密码 |
| collection_name | string | self_recognition_memory | 集合名称 |
| similarity_threshold | float | 0.65 | 向量相似度阈值 |
| hair_color_threshold | float | 0.8 | 发色相似度阈值 |
| eye_white_threshold | float | 0.8 | 眼白颜色相似度阈值 |
| eye_pupil_threshold | float | 0.8 | 眼瞳颜色相似度阈值 |
| racial_feature_threshold | float | 0.8 | 种族特征相似度阈值 |
| reinforce_on_match | bool | true | 识别成功后把当前特征作为该角色新角度写入 |
| reinforce_min_score | float | 0.92 | 触发强化的最低相似度 |
| dedupe_similarity_threshold | float | 0.97 | 新特征与已有原型相似度 ≥ 此值视为同一角度，不新增 |
| max_prototypes_per_character | int | 12 | 单角色原型上限，超出替换最早一条（0 = 不限） |

## 识别流程

```
用户发送图片
    ↓
解析会话使用的视觉提供商（多模态主模型 或 配置的视觉模型）
    ↓
一次视觉调用：分析图片特征（无人物时输出"无人物"）
    ↓ (有人物)
正则解析颜色特征（parse_color_features_from_text，不调用模型）
    ↓
一次向量化（milvus.get_embedding）+ 一次分组检索（search_grouped，覆盖"自己"和所有已认识的角色）
    ↓
多原型颜色校验（遍历分组内原型，任一角度通过即匹配）
    ↓ (匹配)
可选：匹配后强化（reinforce 写入新角度）→ 生成认知回复（多模态时携带原图）→ 锚定格式守卫
    ↓ (不匹配)
常规图片理解对话 → 锚定格式守卫
```

## 扩展开发

### 添加新的角色类型

1. 在 `milvus_manager.py` 的 `_init_collection` 中添加新字段
2. 创建新的处理器模块，参考 `self_recognition.py`
3. 在 `main.py` 中注册新的指令和处理器

### 自定义特征提取

修改 `image_processor.py` 中的 `analyze_image_for_recognition` 方法的 prompt（v2.2.0+ 已统一为单一入口）。

### 调整识别策略

修改 `recognizer.py` 的 `CharacterRecognizer`：`recognize()` / `_pick_match()` 控制候选分组与多原型校验，`_verify_color_features()` 控制四重颜色阈值逻辑，`reinforce()` / `store_prototype()` 控制强化与去重。检索参数（`max_groups` / `group_size`）在 `CharacterRecognizer.__init__` 中调整。

## 注意事项

1. **向量维度**：确保配置的 `embedding_dim` 与向量模型的实际维度一致
2. **Milvus 认证**：根据部署方式选择正确的认证方式（Token 或用户名密码）
3. **视觉模型**：主模型支持多模态时无需单独配置；否则必须通过 `vision_provider_id` 选择一个支持多模态的模型
4. **会话隔离**：记忆数据按 `session_id` 隔离，不同用户的数据互不干扰
5. **对话关联用 cid，不要用 unified_msg_origin**：`llm_generate(conversation_id=...)` 需要的是对话 cid（`conversation_manager.get_curr_conversation_id(umo)` 返回的 UUID），AstrBot 会把它写进 `x-astrbot-conversation-id` 请求头。传入 `unified_msg_origin`（形如 `平台:消息类型:会话`）时，只要平台实例 ID 含非 ASCII 字符（如中文），httpx 对请求头做 ASCII 编码就会抛 `'ascii' codec can't encode characters in position 0-2`，模型请求根本发不出去——v3.0.1 之前"处理图片必失败"即由此引起
6. **Milvus 网络操作不得阻塞事件循环**：新增 Milvus 操作时写在 `_xxx_sync` 同步方法中并通过 `asyncio.to_thread` 调用；不要在 `async def` 或 `__init__` 中直接调用 `connections.connect`、`Collection` 的 `load/insert/search/query/flush/delete` 等方法，否则无法通过 AstrBot 官方市场的阻塞检查
7. **许可证合规**：本插件采用 AGPL-3.0 许可证，修改后若在网络服务中使用需公开源代码