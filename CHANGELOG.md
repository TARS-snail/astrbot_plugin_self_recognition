# 更新日志

## [3.0.3] - 2026-12-27

### 修复
- **消除 Milvus 同步 I/O 阻塞 asyncio 事件循环的问题**（修复 AstrBot 官方插件市场自动化阻塞检查的 4 项报错）
  - `MilvusManager.__init__` 只做配置与状态初始化，不再同步连接 Milvus；连接与集合初始化移至 `async initialize()`，由插件新增的 AstrBot 生命周期 `async initialize(self)` 调用，内部通过 `asyncio.to_thread` 在线程池执行
  - `add_memory`、`add_memory_with_embedding` 中的 `collection.insert()` / `flush()` 改为在线程池执行
  - `search_memory`、`query_memories`、`query_all_memories`、`get_memory_by_id`、`query_prototypes`、`delete_memories` 中的 `load` / `search` / `query` / `delete` / `flush` 统一收进同步辅助函数并用 `asyncio.to_thread` 调用
  - 识别热路径 `search_grouped`（含分组不可用时的普通检索回退）整体放入 `asyncio.to_thread` 执行；`_load_collection_sync()` 保证集合只在首次使用时 `load()` 一次，不再每次查询重复 `load`
  - 连接检查与断线重连改走 `_ensure_milvus_connected_async()`（内部线程池重连 + `asyncio.Lock` 防并发重复重连）；Milvus 启动时不可达或后续恢复时，插件无需重启即可按需自动重连
  - 卸载时 `terminate()` 改为 `await self.milvus_manager.disconnect_async()`，断开连接同样在线程池执行

## [3.0.2] - 2026-12-22

### 修复
- **修复 AstrBot 4.30.0+ 插件完全无法加载的问题**：`metadata.yaml` 的 `dependencies` 被写成了 pip 包列表（`pymilvus`、`aiohttp`），而 AstrBot 4.30.x 要求该字段仅用于声明 AstrBot 插件依赖，且必须是 `author/name: "版本范围"` 的映射，加载器因此抛出 `PluginDependencyError: Plugin dependencies must map author/name to a version range`，导致插件在 4.30.5 上加载失败（生产日志 `Failed to load plugin astrbot_plugin_self_recognition`）
  - 移除 `metadata.yaml` 中错误的 `dependencies` 列表；第三方 Python 依赖继续由 `requirements.txt` 声明（`pymilvus>=2.3.0`、`aiohttp>=3.8.0`）
  - 版本同步至 `metadata.yaml` / `main.py` / `README.md`

## [3.0.1] - 2026-10-15

### 修复
- **修复 AstrBot 4.29.0 及以上版本"发送图片必定失败"的问题**：图片回复把 `unified_msg_origin`（形如 `平台:消息类型:会话`）当作 `conversation_id` 传给 `llm_generate`，而 AstrBot 4.29.0 起会把该值写进 `x-astrbot-conversation-id` 请求头；平台实例 ID 含非 ASCII 字符（如中文）时，httpx 对请求头做 ASCII 编码会抛出 `'ascii' codec can't encode characters in position 0-2: ordinal not in range(128)`，模型请求根本没发出去，用户只会看到"处理图片时出了点问题，稍后再试试吧"
  - 新增 `_get_conversation_id()`：通过 `conversation_manager.get_curr_conversation_id(umo)` 取当前对话的 cid（UUID，纯 ASCII），与 AstrBot 主流程传入的 `req.conversation.cid` 语义一致
  - `main.py`、`modules/self_recognition.py`、`modules/character_recognition.py` 共 6 处 `llm_generate(conversation_id=...)` 与 3 处 `enforce_anchored_reply(...)` 改为传递 cid，不再传 `unified_msg_origin`
  - 平台实例 ID 为纯英文时不会触发，因此该问题只在 AstrBot 4.29.0+ 且平台实例 ID 含非 ASCII 字符时出现；升级 AstrBot 后无需重建角色记忆

## [3.0.0] - 2026-09-12

### 新增
- **多模态主模型直连识别**：当主模型支持多模态（`provider_config.modalities` 含 `image`）时，不再把图片转发给独立的视觉模型做文字转述，而是直接把图片作为视觉输入交给主模型，识别与回复都由主模型完成
  - 新增 `modules/vision_router.py`：`provider_supports_image` / `get_main_model_info` / `resolve_vision_provider_id`；未配置模态（`None` 或 `[]`）时按 AstrBot 约定视为支持
  - 新增配置项 `prefer_main_model_vision`（默认开启），关闭后始终使用 `vision_provider_id` 配置的视觉模型
  - `vision_provider_id` 降级为"主模型不支持多模态"时的回退方案
- **多角度强化（在线学习）**：同一个角色可以记住多个角度/画风的原型，识别时任一角度通过颜色校验即命中
  - 新增 `modules/recognizer.py`：`CharacterRecognizer` 把"分组检索 → 多原型颜色校验 → 匹配后强化"整合成一条统一流程，取代原先"先查自己、再查角色"的两次独立检索
  - 新增 `MatchResult` 数据类，返回命中角色、命中原型、相似度与该角色的原型总数
  - 识别成功后（默认相似度 ≥ 0.92）自动把当前特征作为该角色的新角度写入；与已有原型相似度 ≥ 0.97 视为同一角度不重复新增，达到单角色原型上限（默认 12）时替换最早的一条
  - 新增配置项 `reinforce_on_match`（默认开启）、`reinforce_min_score`（默认 0.92）、`dedupe_similarity_threshold`（默认 0.97）、`max_prototypes_per_character`（默认 12）
- **WebUI 角色管理页面**：新增 `modules/web_api.py` 与 `pages/characters/`，可在 AstrBot WebUI 中管理所有会话的角色记忆
  - 概览统计、按会话/类型/关键字筛选、编辑角色名与特征、批量删除
  - 支持上传图片自动提取特征新增角色，或手动填写特征描述
  - 后端基于 `context.register_web_api()` + `astrbot.api.web` helper，前端使用 `window.AstrBotPluginPage` bridge
- **强锚定格式与回复守卫**：新增 `modules/prompt_anchor.py`
  - 统一"视觉锚定 + 回复锚定"提示词：声明画面为模型亲眼所见，并用 5 条规则约束第一人称、人设与长度一致、禁止出现"图片/照片/截图"、禁止复述画面描述与特征标签
  - `enforce_anchored_reply()` 检测违规（元信息词汇 / 特征标签 / 超长）后自动重写一次，仍违规则做确定性清理（删除违规句子，必要时做词汇替换），保证不把违规内容发给用户
- **MilvusManager 新增读/写辅助方法**（均不抛异常）
  - `add_memory_with_embedding()`：使用已算好的向量直接写入，不再调用向量模型
  - `search_grouped()`：按 `character_name` 分组检索，同一角色的多条原型只占一个候选名额；服务端不支持分组时自动退回普通检索 + Python 分组
  - `query_prototypes()`：查询某个角色（或"自己"）的全部原型，按时间升序

### 变更
- **补齐插件元数据**：`metadata.yaml` 新增 `short_desc`（市场卡片短描述）与 `repo`（仓库地址，指向 GitHub 镜像）
- `requirements.txt` 行尾统一为 LF（原首行为 CRLF，虽然 pip 能正常解析，但不整洁）
- `.gitignore` 补充忽略运行时 `temp/` 目录
- **识别流程合并为单次遍历**：`on_image_message` 从"人物检测调用 → 特征提取调用 → 查自己 → 查角色"改为一次视觉调用 `analyze_image_for_recognition`（无人物时返回"无人物"）+ 一次向量化 + 一次分组检索
  - 一次图片消息的模型调用由 2 次视觉 + 1~3 次文本结构化 + 2 次向量降到 1 次视觉 + 1 次向量 + 1 次分组检索（外加一次回复生成）
- **特征提取输出格式收紧**：`analyze_image_for_recognition` 的提示词改为强制输出固定 6 行【标签】格式，禁止任何额外说明；图片中没有人物时输出"无人物"，识别流程据此跳过向量匹配（`feature_indicates_no_person`）
- **颜色特征改为纯正则解析**：新增 `image_processor.parse_color_features_from_text()`，按【发色】【发型】【眼白颜色】【眼瞳颜色】【呆毛】【种族特征】标签切分；`extract_color_features()` 优先返回正则结果，只有文本中没有标签时才回退到模型
- **`/认识自己`、`/认识角色` 支持反复强化**：对同一名称多轮发送不同角度/画风即可持续增强，回复会说明本次是新增/更新/替换，例如 `✅ 已记住 能天使 的第 2 个角度！`、`♻️ …这个角度已经记过啦，已更新该角度的特征（当前共 3 个角度）`、`🔁 …角度已达上限 12，已替换最早记住的一条`
- **`/角色列表` 显示角度数量**：形如 `• 能天使（5 个角度）`，并统计角色总数与角度记录总数
- **`/角色认知设置` 增加识别参数**：识别方式（分组检索）、匹配后强化、原型去重阈值、单角色原型上限
- **`delete_memories()` 新增 `flush` 参数**：识别热路径上的原型替换传 `flush=False`，避免单次 flush 拖慢回复
- **移除颜色特征缓存**：删除 `MilvusManager.color_features_cache` 及 `update_color_cache` / `get_color_cache`，颜色特征改为正则即时解析，缓存已无必要
- **`search_memory` / `query_memories` 降级为底层工具方法**：保留但仍可用，主流程不再调用
- **代码整理**：移除 `image_processor.py` 中被后定义覆盖的重复方法 `analyze_self_image` / `analyze_character_image`

### 修复
- **旧版本 AstrBot 上插件会整体加载失败**：`main.py` 与 `modules/__init__.py` 无条件导入 `web_api`，而该模块依赖 AstrBot 4.27+ 才提供的 `astrbot.api.web`。现已改为容错导入，缺少该模块时自动降级为"仅指令功能"
- **临时图片写入了插件自身目录**：`ImageProcessor` 的临时目录由 `<插件目录>/temp` 改为 AstrBot 数据目录 `data/plugin_data/astrbot_plugin_self_recognition/temp`（定位失败时回退系统临时目录）
- **修复近义色系被判定为不同颜色**：`calculate_color_similarity()` 改为收集描述中出现的全部色系并新增橙/黄两个色系；存储的"橙黄色（…接近琥珀色）"与查询的"琥珀色"从 0.30 提升到 0.80，解决同一角色换画师就被判为不匹配的问题
- **修复同一角色多条记录互相挤占**：原先普通 `top_k=3` 检索可能返回 `[A, A, A]`，其他角色根本没有机会参与匹配；改用分组检索后返回 `[A, B]`，其他角色同样能得到校验机会
- **多原型兜底**：`_pick_match()` 按分数顺序遍历一个角色的多个原型，第一个通过发色/眼白/眼瞳/种族校验的原型即算命中，任一记住过的角度都能代表该角色

### 说明
- WebUI 页面依赖 AstrBot 插件 Pages 能力（4.27+）；低版本会自动跳过 `register_web_api` 注册，指令功能不受影响
- `check_if_image_has_person` 保留为可选辅助方法，主流程不再调用（是否有人物由一次视觉调用的"无人物"结果判定）

---

## [2.2.1] - 2026-05-26

### 修复
- **修复自动识别时 `character_name` 未定义错误**
  - 根因：`image_processor.py` 的 `analyze_image_for_recognition` 方法签名缺少 `character_name` 参数，但方法内部第 165 行直接引用了该变量
  - 当 `main.py` 的自动识别流程直接调用 `analyze_image_for_recognition(img_base64)` 时（不带 `character_name` 参数），触发 `NameError: name 'character_name' is not defined`
  - 修复：为 `analyze_image_for_recognition` 添加默认参数 `character_name: str = ""`
  - 同时兼容 `analyze_self_image` 和 `analyze_character_image` 的调用方式

---

## [2.2.0] - 2026-05-25

### 重要变更
- **许可证变更**：从 MIT License 变更为 **GNU Affero General Public License v3.0 (AGPL-3.0)**
  - 采用 AGPL-3.0 以保障开源生态：若修改本插件并在网络服务中使用，需向用户公开源代码
  - 详见项目根目录 [LICENSE](./LICENSE) 文件

### 修复
- **统一角色识别逻辑**：修复"认识角色之后同一张图发回去认不出来"的问题
  - 根因：自我识别和角色识别的特征提取、缓存机制、验证逻辑各自独立，导致行为不一致
  - `image_processor.py`：将 `analyze_self_image`、`analyze_character_image`、`analyze_image_for_recognition` 三个方法统一为同一个 prompt 模板和调用入口，确保认识自己/认识角色/自动识别时视觉模型输出格式完全一致
  - `self_recognition.py` & `character_recognition.py`：提取统一的 `_verify_color_features` 方法，自己和角色识别共用同一套颜色特征验证逻辑（发色/眼白/眼瞳/种族特征四重验证）
  - 缓存机制统一：颜色特征缓存全部集中到 `milvus_manager.color_features_cache`，使用带标签的缓存键（`{session_id}_self` 和 `{session_id}_{character_name}`），消除两套缓存导致的数据不一致
  - 修复缓存条件 bug：原代码使用 `color_features.get("eye_color")` 判断，但正确键名应为 `eye_pupil_color`，导致缓存经常无法写入，识别时跳过颜色验证

---

## [2.1.5] - 2026-05-09

### 修复
- **修正会话控制**：参考 AstrBot 官方文档和 `virtual_camera` 插件，修正 `event.stop_event()` 的调用方式
  - 将所有 command handler 和 event handler 中的 `event.stop_event()` 从开头移到 `finally` 块中
  - 确保无论会话流程正常结束、超时（`TimeoutError`）还是发生异常，事件都会被正确停止
  - `on_image_message` 中前置校验失败时直接 `return`，不再调用 `stop_event()`，避免误拦截其他插件消息
  - 修改 `main.py` 的 `teach_self`、`teach_character`、`list_characters`、`show_settings`、`on_image_message`

---

## [2.1.4] - 2026-05-06

### 修复
- **修复图片回复过长问题**：在常规识图、自我认知和角色认知的回复生成中，明确要求 LLM 回复尽量简短（通常1-2句话即可），避免收到图片后产生多段超长回复
- **修复转述功能表述**：将提示词中的"用户发送了一张图片"改为"你看到的画面"，并明确要求 LLM 不要提及"图片"、"照片"、"截图"或"用户发给我的图"
  - 让原本不支持多模态的 LLM 通过视觉模型的识别结果，模拟 AI 自己亲眼看到场景，而非收到用户发来的图片消息
  - 修改 `main.py` 的 `_handle_normal_image_conversation`
  - 修改 `modules/self_recognition.py` 的 `generate_self_response`
  - 修改 `modules/character_recognition.py` 的 `generate_character_response`
- **优化对话历史存储措辞**：将存入对话历史的"[图片消息]"改为"（你看到的画面：...）"，保持与转述功能一致的视角

---

## [2.1.3] - 2026-04-27

### 修复
- **修复图片处理后回复格式/长度突变的问题**：插件处理图片时通过 `llm_generate` 传入了自定义 `system_prompt`，完全覆盖了 AI 原有的角色设定系统提示词，导致回复长度变长、格式风格突变、语气不一致
  - 将图片分析信息从 `system_prompt` 移到用户 `prompt` 中
  - 不再覆盖系统提示词，让 LLM 保留原有的角色性格设定和语言风格约束
  - 修改 `main.py` 的 `_handle_normal_image_conversation`
  - 修改 `modules/self_recognition.py` 的 `generate_self_response`
  - 修改 `modules/character_recognition.py` 的 `generate_character_response`

---

## [2.1.2] - 2026-04-22

### 修复
- **修复对话管理器属性名错误**：原代码使用驼峰格式 `self.context.conversationManager`，现已修正为下划线格式 `self.context.conversation_manager`，符合 AstrBot API 规范
  - 修复 `_get_recent_context` 方法中的属性调用
  - 修复 `_add_to_conversation_history` 方法中的属性调用

---

## [2.1.1] - 2026-04-22

### 修复
- **修复 `/角色列表` 指令报错**：原代码使用 `search_memory(query_text="", ...)` 查询角色列表，空字符串导致 Embedding API 返回 `"input.texts should not be null"` 错误
  - 新增 `query_memories` 方法，使用 Milvus `collection.query()` 直接基于过滤表达式查询记录，无需调用 Embedding API
  - `list_known_characters` 方法改用 `query_memories` 替代 `search_memory`
- **防御性检查**：在 `get_embedding` 方法入口增加空文本检查，防止空字符串被发送到 Embedding API

---

## [2.1.0] - 2026-04-21

### 新增功能
- **对话历史存入**：将图片识别结果和AI回复存入对话历史，解决AI不知道自己看过图片导致对话跳跃的问题
  - 识别到自己时：存入用户消息（包含图片描述和自身特征）和AI回复
  - 识别到角色时：存入用户消息（包含图片描述和角色特征）和AI回复
  - 常规识图时：存入用户消息（包含图片内容描述）和AI回复
  - 使用 `conversation_manager.add_message_pair()` 方法将消息对写入当前对话历史
  - 后续对话中AI可以回顾之前看过什么图片、识别了什么角色，保持对话连贯性

---

## [2.0.2] - 2026-04-20

### 新增功能
- **语言风格保持**：在所有回复生成时，明确要求 LLM 保持与对话上下文一致的语言风格、格式和用语习惯
  - 自动学习并延续原有的说话方式（如括号描述动作、特殊表达习惯等）
  - 保持相同的句式结构、语气词和表达习惯
  - 让回复自然融入之前的对话风格中，提供更连贯的对话体验

### 改进
- **优化 system_prompt 设计**：在 `main.py`、`self_recognition.py` 和 `character_recognition.py` 的所有回复生成函数中增强提示词
  - 新增第4条关键要求：保持语言风格一致性
  - 详细说明需要保持的语言特征类型
  - 强调根据对话上下文自然融入回复风格

---

## [2.0.1] - 2026-04-20

### 新增功能
- **增强特征识别**：新增眼白颜色、眼瞳颜色、种族特征的识别和对比
  - 眼白颜色：通常为白色，特殊角色可能有其他颜色
  - 眼瞳颜色：虹膜颜色，支持异色瞳描述
  - 种族特征：猫耳、龙角、尾巴、翅膀等非人类特征
- **种族特征相似度计算**：新增 `calculate_feature_similarity` 方法，支持多种族特征对比
- **独立阈值配置**：各项特征相似度阈值可在 WebUI 独立配置
  - `hair_color_threshold` - 发色相似度阈值
  - `eye_white_threshold` - 眼白颜色相似度阈值
  - `eye_pupil_threshold` - 眼瞳颜色相似度阈值
  - `racial_feature_threshold` - 种族特征相似度阈值

### 改进
- **图片消息处理优化**：模拟 AI 拥有视觉能力
  - 将"用户发了一个图片过来"改为"我看到了..."
  - 以第一人称视角自然地回应图片内容
- **上下文回顾功能**：自动获取最近 5 条对话历史
  - 确定当前话题和语境
  - 参照上下文生成更自然的回复
- **视觉模型提示词优化**：使用结构化格式提取特征，确保特征提取的完整性和一致性
- **特征对比逻辑增强**：从原来的发色+瞳色两项对比，扩展为发色+眼白+眼瞳+种族特征四项对比
- **兼容旧格式**：支持旧版本存储的特征数据，自动兼容 `eye_color` 字段
- 优化 system_prompt 设计，让回复更加拟人化

### 修复
- **修复重复日志问题**：优化图片识别流程，在 main.py 中提前进行人物检测和特征提取，避免 self_recognition 和 character_recognition 模块重复调用视觉模型导致的重复日志
- **修复颜色特征缓存丢失问题**：当颜色特征缓存为空时，自动从数据库存储的记忆文本中提取颜色特征，解决插件重启后所有图片都被误识别为自己的问题
- **删除多余的日志输出**：移除 `generate_self_response`、`generate_character_response` 和 `_handle_normal_image_conversation` 中的重复日志，避免日志污染

---

## [2.0.0] - 2026-04-20

### 重构
- **模块化重构**：将插件拆分为多个独立模块，便于维护和扩展
  - `modules/milvus_manager.py` - Milvus 数据库管理模块
  - `modules/image_processor.py` - 图片处理和特征提取模块
  - `modules/self_recognition.py` - 认识自己功能模块
  - `modules/character_recognition.py` - 认识角色功能模块（新增）

### 新增功能
- **认识角色功能**：使用 `/认识角色` 指令，让 AI 记住其他角色的形象
- **角色列表指令**：使用 `/角色列表` 查看已认识的所有角色
- **数据库字段扩展**：新增 `character_type` 和 `character_name` 字段，区分自己和其他角色

### 修复
- **修复数据库连接配置错误**：原代码使用 `milvus_db_id` 读取配置，现已修正为 `milvus_db_name`，确保正确连接到 WebUI 配置的指定数据库

### 改进
- **自动识别优先级**：图片识别时优先检查是否是自己，其次检查是否是已认识的角色
- **角色颜色特征缓存**：为每个角色单独缓存颜色特征，提高识别准确性
- **日志信息优化**：统一使用 `[角色认知]` 作为日志前缀

### 指令变更
- `/认识自己` - 教 AI 认识自己的形象（保持不变）
- `/认识角色` - 教 AI 认识其他角色的形象（新增）
- `/角色列表` - 查看已认识的角色列表（新增）
- `/角色认知设置` - 查看当前配置（原 `/自我认知设置`）

---

## [1.0.0] - 初始版本

### 功能
- 使用 `/认识自己` 指令让 AI 记住自己的形象
- 自动识别图片中是否有自己
- 双重验证机制：向量相似度 + 颜色特征检查
- 支持 Milvus 向量数据库存储
- 支持自定义向量模型 API