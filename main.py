"""
角色认知插件 - 主入口
版本: 3.0.3
作者: TARS_snail

让 AI 认识你希望ta记住的形象，自动知道用户发送的图片中是否有这些角色，并以第一人称回应。
主模型支持多模态时直接由主模型识别图片，不再经过视觉模型转述；
支持对同一角色多轮强化（多角度原型 + 匹配后自动学习），并提供 WebUI 角色管理页面。
"""
import json
from pathlib import Path
from typing import List, Optional

from astrbot.api.event import filter, AstrMessageEvent, MessageChain
from astrbot.api.star import Context, Star, register
from astrbot.api import logger
from astrbot.api.message_components import Image, Plain
from astrbot.core.agent.message import AssistantMessageSegment, UserMessageSegment, TextPart

from .modules.milvus_manager import MilvusManager
from .modules.image_processor import (
    ImageProcessor,
    feature_indicates_no_person,
    parse_color_features_from_text,
)
from .modules.recognizer import CharacterRecognizer
from .modules.self_recognition import SelfRecognitionHandler
from .modules.character_recognition import CharacterRecognitionHandler
from .modules.prompt_anchor import build_vision_prompt, enforce_anchored_reply
from .modules.vision_router import get_main_model_info

try:
    # WebUI 后端依赖 astrbot.api.web（AstrBot 4.27+）；旧版本缺失时降级为仅指令功能
    from .modules.web_api import CharacterWebAPI
except Exception as _web_api_error:
    CharacterWebAPI = None
    logger.warning(f"[角色认知] 当前 AstrBot 不支持插件 Pages，将跳过 WebUI 后端: {_web_api_error}")

PLUGIN_VERSION = "3.0.3"


@register("astrbot_plugin_self_recognition", "TARS_snail", "角色认知插件——让AI认出图片中的自己和其他角色", PLUGIN_VERSION)
class SelfRecognitionPlugin(Star):
    """角色认知插件主类"""

    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        self.config = config or {}

        # 配置参数
        self.vision_provider_id = self.config.get("vision_provider_id", "")
        self.similarity_threshold = self.config.get("similarity_threshold", 0.65)
        self.prefer_main_model_vision = self.config.get("prefer_main_model_vision", True)

        # 各项特征阈值配置
        self.hair_color_threshold = self.config.get("hair_color_threshold", 0.8)
        self.eye_white_threshold = self.config.get("eye_white_threshold", 0.8)
        self.eye_pupil_threshold = self.config.get("eye_pupil_threshold", 0.8)
        self.racial_feature_threshold = self.config.get("racial_feature_threshold", 0.8)

        # 多角度强化（在线学习）配置
        self.reinforce_on_match = self.config.get("reinforce_on_match", True)
        self.reinforce_min_score = self.config.get("reinforce_min_score", 0.92)
        self.dedupe_similarity_threshold = self.config.get("dedupe_similarity_threshold", 0.97)
        self.max_prototypes_per_character = self.config.get("max_prototypes_per_character", 12)

        # 初始化模块
        self._init_modules()

        # 注册 WebUI 后端 API
        self._register_web_apis()

        logger.info(f"[角色认知] 插件初始化完成 v{PLUGIN_VERSION}")
        logger.info(f"[角色认知] 视觉模型提供商: {self.vision_provider_id or '未配置'}")
        logger.info(f"[角色认知] 优先使用多模态主模型识图: {self.prefer_main_model_vision}")
        logger.info(f"[角色认知] 特征阈值 - 发色: {self.hair_color_threshold}, 眼白: {self.eye_white_threshold}, 眼瞳: {self.eye_pupil_threshold}, 种族: {self.racial_feature_threshold}")
        logger.info(
            f"[角色认知] 识别后强化: {self.reinforce_on_match} (最低相似度 {self.reinforce_min_score}), "
            f"原型去重阈值: {self.dedupe_similarity_threshold}, 单角色原型上限: {self.max_prototypes_per_character or '不限'}"
        )

    async def initialize(self):
        """AstrBot 异步生命周期初始化（Milvus 连接在线程池执行，不阻塞事件循环）"""
        await self.milvus_manager.initialize()

    def _init_modules(self):
        """初始化各功能模块"""
        # Milvus 管理器
        self.milvus_manager = MilvusManager(self.config)

        # 图片处理器
        self.image_processor = ImageProcessor(
            context=self.context,
            vision_provider_id=self.vision_provider_id,
            similarity_threshold=self.similarity_threshold,
            hair_color_threshold=self.hair_color_threshold,
            eye_white_threshold=self.eye_white_threshold,
            eye_pupil_threshold=self.eye_pupil_threshold,
            racial_feature_threshold=self.racial_feature_threshold,
            prefer_main_model_vision=self.prefer_main_model_vision
        )

        # 角色识别器（分组检索 + 多原型校验 + 匹配后强化）
        self.recognizer = CharacterRecognizer(
            context=self.context,
            milvus_manager=self.milvus_manager,
            image_processor=self.image_processor,
            config=self.config
        )

        # 认识自己处理器
        self.self_recognition_handler = SelfRecognitionHandler(
            context=self.context,
            milvus_manager=self.milvus_manager,
            image_processor=self.image_processor,
            recognizer=self.recognizer
        )

        # 认识角色处理器
        self.character_recognition_handler = CharacterRecognitionHandler(
            context=self.context,
            milvus_manager=self.milvus_manager,
            image_processor=self.image_processor,
            recognizer=self.recognizer
        )

        # WebUI 角色管理后台（旧版本 AstrBot 缺少 astrbot.api.web 时为 None）
        self.web_api = CharacterWebAPI(self) if CharacterWebAPI else None

    def _register_web_apis(self):
        """注册插件 Pages 的后端 API（旧版本 AstrBot 不支持时自动跳过）"""
        if self.web_api is None or not hasattr(self.context, "register_web_api"):
            logger.warning("[角色认知] 当前 AstrBot 不支持插件 Pages，跳过 WebUI 后端注册")
            return
        try:
            self.web_api.register_routes()
            logger.info("[角色认知] WebUI 角色管理后端 API 已注册")
        except Exception as e:
            logger.error(f"[角色认知] 注册 WebUI 后端 API 失败: {e}")

    # ==================== 指令：认识自己 ====================
    @filter.command("认识自己")
    async def teach_self(self, event: AstrMessageEvent):
        """教 AI 认识自己的形象"""
        try:
            async for result in self.self_recognition_handler.handle_teach_self(event):
                yield result
        finally:
            event.stop_event()

    # ==================== 指令：认识角色 ====================
    @filter.command("认识角色")
    async def teach_character(self, event: AstrMessageEvent):
        """教 AI 认识其他角色的形象"""
        try:
            async for result in self.character_recognition_handler.handle_teach_character(event):
                yield result
        finally:
            event.stop_event()

    # ==================== 指令：角色列表 ====================
    @filter.command("角色列表")
    async def list_characters(self, event: AstrMessageEvent):
        """查看已认识的角色列表"""
        try:
            result = await self.character_recognition_handler.list_known_characters(event)
            yield event.plain_result(result)
        finally:
            event.stop_event()

    # ==================== 指令：设置查看 ====================
    @filter.command("角色认知设置")
    async def show_settings(self, event: AstrMessageEvent):
        """查看当前插件设置"""
        try:
            if self.milvus_manager.use_custom_embedding:
                embedding_mode = f"自定义向量模型 (API: {self.milvus_manager.custom_embedding_api_base or '默认阿里云'}, 模型: {self.milvus_manager.custom_embedding_model}, 维度: {self.milvus_manager.custom_embedding_dim})"
            else:
                embedding_mode = "未配置向量模型 API Key"

            milvus_status = "✅ 已连接" if self.milvus_manager.is_connected() else f"❌ 未连接 ({self.milvus_manager.get_error()})"

            # 视觉识别模式：主模型支持多模态时直接由主模型识别
            main_provider_id, multimodal = await get_main_model_info(self.context, event.unified_msg_origin)
            if multimodal and self.prefer_main_model_vision:
                vision_mode = f"主模型直连识别（{main_provider_id}）"
            else:
                vision_provider = self.vision_provider_id or main_provider_id or "未配置"
                vision_mode = f"视觉模型转述（{vision_provider}）"

            msg = f"""🧠 角色认知插件当前设置 (v{PLUGIN_VERSION})：

📦 Milvus 状态: {milvus_status}
📍 地址: {self.milvus_manager.milvus_host}:{self.milvus_manager.milvus_port}
🗄️ 数据库: {self.milvus_manager.milvus_db_name}
📁 集合: {self.milvus_manager.collection_name}
🎯 向量相似度阈值: {self.similarity_threshold}
🎨 发色相似度阈值: {self.hair_color_threshold}
👁️ 眼白颜色阈值: {self.eye_white_threshold}
🔮 眼瞳颜色阈值: {self.eye_pupil_threshold}
🐱 种族特征阈值: {self.racial_feature_threshold}
👁️ 视觉识别模式: {vision_mode}
🔤 向量模型模式: {embedding_mode}

🎯 识别方式: 分组检索（同一角色的多个角度只占一个候选位）
🔁 匹配后强化: {'开启' if self.reinforce_on_match else '关闭'}（最低相似度 {self.reinforce_min_score}）
♻️ 原型去重阈值: {self.dedupe_similarity_threshold}
📚 单角色原型上限: {self.max_prototypes_per_character or '不限'}

使用方法：
• /认识自己 - 教 AI 认识自己的形象
• /认识角色 - 教 AI 认识其他角色
• /角色列表 - 查看已认识的角色
• /角色认知设置 - 查看当前配置
• 发送图片 - 自动识别图中是否有自己或认识的角色

🖥️ 角色管理：AstrBot WebUI → 插件 → 角色认知 → 「角色管理」页面
"""
            yield event.plain_result(msg)
        finally:
            event.stop_event()

    # ==================== 自动识别图片 ====================
    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_image_message(self, event: AstrMessageEvent):
        """处理图片消息，自动识别角色"""
        # 检查消息中是否有图片
        image_comps = [comp for comp in event.message_obj.message if isinstance(comp, Image)]
        if not image_comps:
            return

        # 获取图片
        img_url_or_path = self.image_processor.get_image_url_from_component(image_comps[0])
        if not img_url_or_path:
            return

        # 解析图片数据
        image_data = await self.image_processor.resolve_image_data(img_url_or_path)
        if not image_data:
            return

        # 保存临时图片
        temp_file_path = self.image_processor.save_temp_image(image_data)
        if not temp_file_path:
            return

        try:
            event.stop_event()

            # 检查 Milvus 连接
            if not self.milvus_manager.is_connected():
                logger.warning("[角色认知] Milvus 未连接，跳过角色认知功能")
                return

            # 读取图片并转为base64
            with open(temp_file_path, "rb") as f:
                img_bytes = f.read()
            ext = temp_file_path.suffix.lower()
            img_base64 = self.image_processor.image_bytes_to_base64(img_bytes, ext)

            session_id = event.unified_msg_origin
            user_text = event.message_str

            # 解析图像识别提供商：主模型支持多模态时直接由主模型识别
            vision_provider_id = await self.image_processor.resolve_vision_provider(session_id)

            # 一次视觉调用同时完成"是否有人物"和"特征提取"：没有人物时模型会返回"无人物"
            feature_desc = await self.image_processor.analyze_image_for_recognition(
                img_base64, provider_id=vision_provider_id
            )
            if not feature_desc or feature_indicates_no_person(feature_desc):
                logger.info("[角色认知] 图片中未检测到人物，进行常规识图对话")
                await self._handle_normal_image_conversation(event, img_base64, user_text, vision_provider_id)
                return

            # 结构化颜色特征（纯正则解析，不额外调用模型）；解析不出来说明模型没按格式输出
            current_colors = parse_color_features_from_text(feature_desc)
            if not (current_colors.get("hair_color") or current_colors.get("eye_pupil_color")):
                logger.warning("[角色认知] 特征描述不符合结构化格式，进行常规识图对话")
                await self._handle_normal_image_conversation(
                    event, img_base64, user_text, vision_provider_id, feature_desc
                )
                return

            # 一次向量化 + 一次分组检索，同时匹配"自己"和所有已认识的角色
            match = await self.recognizer.recognize(
                session_id=session_id,
                feature_desc=feature_desc,
                current_colors=current_colors,
                provider_id=vision_provider_id,
            )

            if match and match.is_self:
                # 匹配到自己，生成自我认知回复
                reply = await self.self_recognition_handler.generate_self_response(
                    event, img_base64, match.features, user_text
                )
                await event.send(MessageChain([Plain(reply)]))
                # 存入对话历史，让AI后续对话能记住看过自己的图片
                observation = f"（你看到的画面：画面中的人物就是你自己，{match.features}）"
                user_msg_text = f"{observation}\n{user_text}" if user_text else observation
                await self._add_to_conversation_history(event, user_msg_text, reply)
                return

            if match:
                # 匹配到角色，生成角色认知回复
                reply = await self.character_recognition_handler.generate_character_response(
                    event, img_base64, match.character_name, match.features, user_text
                )
                await event.send(MessageChain([Plain(reply)]))
                # 存入对话历史，让AI后续对话能记住看过该角色的图片
                observation = f"（你看到的画面：画面中的人物是你认识的{match.character_name}，{match.features}）"
                user_msg_text = f"{observation}\n{user_text}" if user_text else observation
                await self._add_to_conversation_history(event, user_msg_text, reply)
                return

            # 未匹配到任何已认知形象，进行常规识图对话
            logger.info("[角色认知] 未匹配到任何已认知形象，进行自然对话")
            await self._handle_normal_image_conversation(
                event, img_base64, user_text, vision_provider_id, feature_desc
            )

        except Exception as e:
            logger.error(f"[角色认知] 自动识别异常: {e}")
            await event.send(MessageChain([Plain("处理图片时出了点问题，稍后再试试吧。")]))
        finally:
            if temp_file_path:
                self.image_processor.cleanup_temp_file(temp_file_path)

    async def _get_recent_context(self, event: AstrMessageEvent, max_turns: int = 5) -> str:
        """
        获取最近N轮对话上下文

        Args:
            event: 消息事件
            max_turns: 最大轮数

        Returns:
            格式化的上下文文本
        """
        try:
            conv_mgr = self.context.conversation_manager
            if not conv_mgr:
                logger.warning("[角色认知] 对话管理器不可用")
                return ""

            uid = event.unified_msg_origin
            curr_cid = await conv_mgr.get_curr_conversation_id(uid)
            if not curr_cid:
                return ""

            conversation = await conv_mgr.get_conversation(uid, curr_cid)
            if not conversation or not conversation.history:
                return ""

            # 解析历史记录
            try:
                history = json.loads(conversation.history) if isinstance(conversation.history, str) else conversation.history
            except json.JSONDecodeError:
                logger.warning("[角色认知] 历史记录解析失败")
                return ""

            if not isinstance(history, list):
                return ""

            # 提取最近的对话（每轮包含user和assistant两条消息）
            recent_messages = history[-(max_turns * 2):]

            context_parts = []
            for msg in recent_messages:
                role = msg.get("role", "")
                content = msg.get("content", "")

                # 处理content可能是列表的情况
                if isinstance(content, list):
                    text_parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text_parts.append(part.get("text", ""))
                        elif isinstance(part, str):
                            text_parts.append(part)
                    content = " ".join(text_parts)

                if role == "user":
                    context_parts.append(f"用户：{content}")
                elif role == "assistant":
                    context_parts.append(f"AI：{content}")

            if context_parts:
                return "\n".join(context_parts)
            return ""

        except Exception as e:
            logger.error(f"[角色认知] 获取上下文失败: {e}")
            return ""

    async def _get_conversation_id(self, event: AstrMessageEvent) -> Optional[str]:
        """
        获取当前会话的对话 ID（cid），用于让 provider 请求关联到当前对话

        注意：关联对话需要的是 cid（UUID），不能传 `event.unified_msg_origin`。

        Args:
            event: 消息事件

        Returns:
            当前对话的 cid；取不到时返回 None
        """
        try:
            conv_mgr = self.context.conversation_manager
            if not conv_mgr:
                return None
            return await conv_mgr.get_curr_conversation_id(event.unified_msg_origin)
        except Exception as e:
            logger.warning(f"[角色认知] 获取对话 ID 失败: {e}")
            return None

    async def _add_to_conversation_history(self, event: AstrMessageEvent, user_msg_text: str, assistant_msg_text: str):
        """
        将识别结果和回复存入对话历史，解决AI不知道自己看过图片导致对话跳跃的问题

        Args:
            event: 消息事件
            user_msg_text: 用户消息文本（包含图片描述信息）
            assistant_msg_text: AI回复文本
        """
        try:
            conv_mgr = self.context.conversation_manager
            if not conv_mgr:
                logger.warning("[角色认知] 对话管理器不可用，无法存入对话历史")
                return

            uid = event.unified_msg_origin
            curr_cid = await conv_mgr.get_curr_conversation_id(uid)
            if not curr_cid:
                logger.warning("[角色认知] 无法获取当前对话ID，跳过存入对话历史")
                return

            user_msg = UserMessageSegment(content=[TextPart(text=user_msg_text)])
            assistant_msg = AssistantMessageSegment(content=[TextPart(text=assistant_msg_text)])

            await conv_mgr.add_message_pair(
                cid=curr_cid,
                user_message=user_msg,
                assistant_message=assistant_msg,
            )
            logger.info("[角色认知] 已将识别结果和回复存入对话历史")
        except Exception as e:
            logger.error(f"[角色认知] 存入对话历史失败: {e}")

    async def _handle_normal_image_conversation(self, event: AstrMessageEvent, img_base64: str,
                                                user_text: str, vision_provider_id: str = "",
                                                feature_desc: str = ""):
        """
        处理常规图片对话（未匹配到任何已认知形象时）

        主模型支持多模态时直接把图片交给主模型识别，否则由视觉模型转述画面。

        Args:
            event: 消息事件
            img_base64: 图片base64编码
            user_text: 用户消息文本
            vision_provider_id: 图像识别提供商ID
            feature_desc: 已提取的特征描述（可选，用于存入对话历史）
        """
        try:
            main_provider_id, multimodal = await get_main_model_info(self.context, event.unified_msg_origin)
            provider_id = main_provider_id or vision_provider_id or await self.image_processor.resolve_vision_provider(
                event.unified_msg_origin
            )

            # 获取最近对话上下文
            recent_context = await self._get_recent_context(event, max_turns=5)
            curr_cid = await self._get_conversation_id(event)

            image_analysis = ""
            if multimodal:
                # 主模型支持多模态：直接看图，不做文字转述
                prompt = build_vision_prompt(
                    user_text=user_text,
                    recent_context=recent_context,
                    multimodal=True,
                )
                llm_resp = await self.context.llm_generate(
                    chat_provider_id=main_provider_id,
                    prompt=prompt,
                    image_urls=[img_base64],
                    conversation_id=curr_cid
                )
            else:
                # 主模型不支持多模态：由视觉模型转述画面
                image_analysis = await self.image_processor.analyze_image_content(
                    img_base64, provider_id=vision_provider_id
                )
                prompt = build_vision_prompt(
                    observation=image_analysis,
                    user_text=user_text,
                    recent_context=recent_context,
                )
                llm_resp = await self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=prompt,
                    conversation_id=curr_cid
                )

            # 回复格式守卫：违反锚定格式时重写
            reply = await enforce_anchored_reply(
                self.context, provider_id, (llm_resp.completion_text or "").strip(), curr_cid
            )
            await event.send(MessageChain([Plain(reply)]))

            # 存入对话历史，让AI后续对话能记住看过这张图片
            if image_analysis:
                observation = f"（你看到的画面：{image_analysis}）"
            elif feature_desc:
                observation = f"（你看到的画面：{feature_desc}）"
            else:
                observation = "（你看到的画面：用户发来的一张图片，你已经亲眼看过）"
            user_msg_text = f"{observation}\n{user_text}" if user_text else observation
            await self._add_to_conversation_history(event, user_msg_text, reply)
        except Exception as e:
            logger.error(f"[角色认知] LLM 生成回复失败: {e}")
            await event.send(MessageChain([Plain("处理图片时出了点问题，稍后再试试吧。")]))

    async def terminate(self):
        """插件卸载时断开 Milvus 连接"""
        await self.milvus_manager.disconnect_async()
        logger.info("[角色认知] 插件已卸载")
