# 更新日志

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