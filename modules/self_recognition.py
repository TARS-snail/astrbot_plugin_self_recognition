"""
认识自己模块
处理AI认识自己形象的功能
"""
import json
from pathlib import Path
from typing import Optional, List

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import Image, Plain
from astrbot.core.utils.session_waiter import session_waiter, SessionController

from .milvus_manager import MilvusManager
from .image_processor import ImageProcessor, feature_indicates_no_person
from .prompt_anchor import build_vision_prompt, enforce_anchored_reply
from .recognizer import CharacterRecognizer
from .vision_router import get_main_model_info


class SelfRecognitionHandler:
    """认识自己处理器"""

    def __init__(self, context, milvus_manager: MilvusManager, image_processor: ImageProcessor,
                 recognizer: CharacterRecognizer):
        """
        初始化认识自己处理器

        Args:
            context: AstrBot Context
            milvus_manager: Milvus管理器
            image_processor: 图片处理器
            recognizer: 角色识别器（负责原型写入与识别）
        """
        self.context = context
        self.milvus_manager = milvus_manager
        self.image_processor = image_processor
        self.recognizer = recognizer

    async def handle_teach_self(self, event: AstrMessageEvent):
        """
        处理 /认识自己 指令

        每执行一次即记住一个角度，相同角度自动覆盖，达到上限时替换最早的一条。

        Args:
            event: 消息事件
        """
        temp_file_path = None
        try:
            # 检查 Milvus 连接
            if not self.milvus_manager.is_connected():
                error_msg = self.milvus_manager.get_error()
                yield event.plain_result(f"❌ Milvus 数据库连接失败，无法使用自我认知功能。\n错误: {error_msg}\n请检查插件配置中的 Milvus 认证信息。")
                return

            yield event.plain_result("📸 好的，请发送一张我的照片～（可以多轮发送不同角度/画风，发送【取消】可退出）")

            @session_waiter(timeout=60)
            async def wait_for_image(controller: SessionController, img_event: AstrMessageEvent):
                nonlocal temp_file_path

                # 检查是否要取消
                user_text = img_event.message_str.strip()
                if user_text in ["取消", "退出", "结束", "停止", "cancel", "exit"]:
                    await img_event.send(MessageChain([Plain("✅ 已退出认识自己流程")]))
                    controller.stop()
                    return

                image_comps = [comp for comp in img_event.message_obj.message if isinstance(comp, Image)]
                if not image_comps:
                    await img_event.send(MessageChain([Plain("❌ 请发送一张图片，或发送【取消】退出")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                img_url_or_path = self.image_processor.get_image_url_from_component(image_comps[0])
                if not img_url_or_path:
                    await img_event.send(MessageChain([Plain("❌ 图片地址无效")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                image_data = await self.image_processor.resolve_image_data(img_url_or_path)
                if not image_data:
                    await img_event.send(MessageChain([Plain("❌ 图片获取失败")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                temp_file_path = self.image_processor.save_temp_image(image_data)
                if not temp_file_path:
                    await img_event.send(MessageChain([Plain("❌ 图片保存失败")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                await img_event.send(MessageChain([Plain("🔍 正在记住，请稍等...")]))

                with open(temp_file_path, "rb") as f:
                    img_bytes = f.read()
                ext = temp_file_path.suffix.lower()
                img_base64 = self.image_processor.image_bytes_to_base64(img_bytes, ext)

                # 主模型支持多模态时直接使用主模型识图，否则回退到配置的视觉模型
                provider_id = await self.image_processor.resolve_vision_provider(img_event.unified_msg_origin)

                # 分析图片特征
                feature_desc = await self.image_processor.analyze_self_image(
                    img_base64, provider_id=provider_id
                )
                if not feature_desc:
                    await img_event.send(MessageChain([Plain("❌ 分析失败，请重试")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                if feature_indicates_no_person(feature_desc):
                    await img_event.send(MessageChain([Plain("❌ 这张图里没有看到人物形象，请换一张再试试～")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                # 写入记忆：自动去重、按上限替换
                result = await self.recognizer.store_prototype(
                    session_id=img_event.unified_msg_origin,
                    feature_desc=feature_desc,
                    character_type="self",
                    character_name=""
                )

                if not result.get("ok"):
                    error = result.get("error") or "请检查 Milvus 与向量模型配置"
                    await img_event.send(MessageChain([Plain(f"❌ 存储失败：{error}")]))
                    controller.keep(timeout=60, reset_timeout=True)
                    return

                count = result.get("count", 0)
                if result.get("action") == "updated":
                    tip = f"♻️ 这个角度我已经记过啦，已更新我的形象特征（当前共 {count} 个角度）"
                elif result.get("action") == "replaced":
                    tip = f"🔁 我的形象角度已达上限 {self.recognizer.max_prototypes}，已替换最早记住的一条"
                else:
                    tip = f"✅ 认识啦！这是我第 {count} 个角度～"
                await img_event.send(MessageChain([Plain(f"{tip}\n{feature_desc}")]))
                controller.stop()

            await wait_for_image(event)
        except TimeoutError:
            yield event.plain_result("⏰ 操作超时")
        except Exception as e:
            logger.error(f"[角色认知] 认识自己异常: {e}")
            yield event.plain_result(f"❌ 出错: {str(e)}")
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

    async def generate_self_response(
        self,
        event: AstrMessageEvent,
        img_base64: str,
        self_features: str,
        user_text: str
    ) -> str:
        """
        生成认识自己的回复

        主模型支持多模态时，图片直接交给主模型亲眼识别（不做文字转述）；
        否则由视觉模型转述画面后再交给主模型。

        Args:
            event: 消息事件
            img_base64: 图片base64编码
            self_features: 命中角度的特征描述
            user_text: 用户消息文本

        Returns:
            回复文本
        """
        try:
            # 主模型信息：provider_id 用于生成回复，multimodal 决定是否直接看图
            main_provider_id, multimodal = await get_main_model_info(self.context, event.unified_msg_origin)
            provider_id = main_provider_id or await self.image_processor.resolve_vision_provider(
                event.unified_msg_origin
            )

            # 获取最近对话上下文
            recent_context = await self._get_recent_context(event, max_turns=5)
            curr_cid = await self._get_conversation_id(event)

            if multimodal:
                # 主模型支持多模态：直接把图片作为视觉输入交给主模型
                prompt = build_vision_prompt(
                    subject_line="你认出画面中的人物就是你自己。",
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
                vision_provider_id = await self.image_processor.resolve_vision_provider(
                    event.unified_msg_origin
                )
                image_description = await self.image_processor.analyze_image_detail(
                    img_base64, provider_id=vision_provider_id
                )
                prompt = build_vision_prompt(
                    observation=image_description,
                    subject_line=f"画面中的人物就是你自己（你的形象特征：{self_features}）。",
                    user_text=user_text,
                    recent_context=recent_context,
                )
                llm_resp = await self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=prompt,
                    conversation_id=curr_cid
                )

            # 回复格式守卫：违反锚定格式时重写
            reply = (llm_resp.completion_text or "").strip()
            return await enforce_anchored_reply(
                self.context, provider_id, reply, curr_cid
            )
        except Exception as e:
            logger.error(f"[角色认知] LLM 生成回复失败: {e}")
            return "唔，我想说什么来着……能再说一遍吗？"
