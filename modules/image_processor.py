"""
图片处理模块
负责图片分析、特征提取、颜色处理等功能
"""
import os
import re
import base64
import aiohttp
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List

from astrbot.api import logger
from astrbot.api.message_components import Image

from .vision_router import resolve_vision_provider_id as _resolve_vision_provider_id


# 特征提取结果中表示"没有人物"的哨兵值
NO_PERSON_MARKER = "无人物"

# 结构化特征文本中的标签
_FEATURE_TAG_PATTERN = re.compile(r"【(发色|发型|眼白颜色|眼瞳颜色|呆毛|种族特征)】")

# 标签值的首尾噪声字符（视觉模型常用 | 、· 等分隔多个标签）
_FEATURE_VALUE_STRIP = " \u3000|｜·-—–~～,，;；\n\r\t"


def parse_color_features_from_text(text: str) -> Dict[str, str]:
    """
    从结构化特征文本中解析颜色特征（纯正则，不调用模型）

    视觉模型被要求按【发色】【发型】【眼白颜色】【眼瞳颜色】【呆毛】【种族特征】的顺序输出，
    因此可以直接按标签切分取值，识别时无需再调用一次模型做结构化提取。

    Args:
        text: 结构化特征描述文本

    Returns:
        {"hair_color", "eye_white_color", "eye_pupil_color", "racial_features"}
        解析不到任何标签时返回 {}
    """
    if not text:
        return {}

    matches = list(_FEATURE_TAG_PATTERN.finditer(text))
    if not matches:
        return {}

    values = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = text[start:end].strip(_FEATURE_VALUE_STRIP)
        values[match.group(1)] = re.sub(r"\s+", " ", value).strip()

    return {
        "hair_color": values.get("发色", ""),
        "eye_white_color": values.get("眼白颜色", ""),
        "eye_pupil_color": values.get("眼瞳颜色", ""),
        "racial_features": values.get("种族特征", ""),
    }

# 统一的特征提取提示词：只输出固定格式的特征行，便于向量化与后续解析
_FEATURE_EXTRACTION_PROMPT = """请提取这张二次元图片中角色的核心识别特征，严格遵守以下输出格式：

【发色】（如金色、黑色、蓝色、粉色、银色等，如有渐变或挑染请说明）
【发型】（如双马尾、单麻花辫、披肩发、短发、长发、刘海样式等）
【眼白颜色】（通常是白色，特殊角色可能是其他颜色）
【眼瞳颜色】（虹膜颜色，如紫色、蓝色、红色等，异色瞳请说明左右眼颜色）
【呆毛】（有或没有，如有请描述位置和形状）
【种族特征】（非人类特征，如猫耳、狗耳、兔耳、龙角、恶魔角、尾巴、翅膀等，没有则填"无"）

输出要求（必须全部满足）：
1. 只输出以上 6 行，每行以【标签】开头，标签文字必须与上面完全一致；
2. 每行只写该特征的内容，不要空行、不要 Markdown 标题或代码块、不要编号、不要额外分行；
3. 禁止输出任何开场白、总结、解释、道歉或补充说明；
4. 如果图片中没有人物或动漫角色，只输出一行：{no_person_marker}；
5. 描述要简洁，确保不同画师绘制的同一角色都能识别；忽略服饰、表情、姿势、背景等无关信息。"""


def feature_indicates_no_person(feature_desc: str) -> bool:
    """
    判断特征提取结果是否表示"图片中没有人物"

    Args:
        feature_desc: 特征提取结果

    Returns:
        是否没有人物
    """
    if not feature_desc:
        return True
    return feature_desc.strip().startswith(NO_PERSON_MARKER)


class ImageProcessor:
    """图片处理器"""

    def __init__(self, context, vision_provider_id: str, similarity_threshold: float = 0.65,
                 hair_color_threshold: float = 0.8, eye_white_threshold: float = 0.8,
                 eye_pupil_threshold: float = 0.8, racial_feature_threshold: float = 0.8,
                 prefer_main_model_vision: bool = True):
        """
        初始化图片处理器

        Args:
            context: AstrBot Context
            vision_provider_id: 视觉模型提供商ID（主模型不支持多模态时的回退方案）
            similarity_threshold: 向量相似度阈值
            hair_color_threshold: 发色相似度阈值
            eye_white_threshold: 眼白颜色相似度阈值
            eye_pupil_threshold: 眼瞳颜色相似度阈值
            racial_feature_threshold: 种族特征相似度阈值
            prefer_main_model_vision: 主模型支持多模态时是否直接使用主模型识图
        """
        self.context = context
        self.vision_provider_id = vision_provider_id
        self.similarity_threshold = similarity_threshold
        self.hair_color_threshold = hair_color_threshold
        self.eye_white_threshold = eye_white_threshold
        self.eye_pupil_threshold = eye_pupil_threshold
        self.racial_feature_threshold = racial_feature_threshold
        self.prefer_main_model_vision = prefer_main_model_vision

        # 临时图片目录（放在 AstrBot 数据目录下，不写入插件自身目录）
        self.temp_dir = self._resolve_temp_dir()

    @staticmethod
    def _resolve_temp_dir() -> Path:
        """
        解析临时图片目录

        优先使用 AstrBot 的插件数据目录（data/plugin_data/<插件名>/temp），
        定位失败时回退到系统临时目录，保证插件目录始终是干净的。
        """
        plugin_name = Path(__file__).resolve().parent.parent.name
        try:
            from astrbot.core.utils.astrbot_path import get_astrbot_plugin_data_path

            temp_dir = Path(get_astrbot_plugin_data_path()) / plugin_name / "temp"
        except Exception as e:
            logger.warning(f"[角色认知] 无法定位插件数据目录，临时文件改用系统临时目录: {e}")
            import tempfile

            temp_dir = Path(tempfile.gettempdir()) / plugin_name / "temp"

        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir

    async def resolve_vision_provider(self, umo: str) -> str:
        """
        解析当前会话实际使用的图像识别提供商

        主模型支持多模态且开启 prefer_main_model_vision 时返回主模型 ID，
        否则返回配置的视觉模型 ID。

        Args:
            umo: unified_msg_origin

        Returns:
            提供商 ID，均不可用时返回空字符串
        """
        return await _resolve_vision_provider_id(
            self.context,
            umo,
            self.vision_provider_id,
            self.prefer_main_model_vision,
        )

    def _resolve_provider(self, provider_id: Optional[str] = None) -> str:
        """
        确定本次调用使用的提供商

        Args:
            provider_id: 调用方传入的提供商 ID（可选）

        Returns:
            提供商 ID

        Raises:
            ValueError: 没有任何可用的提供商
        """
        resolved = provider_id or self.vision_provider_id
        if not resolved:
            raise ValueError("未配置可用的视觉模型提供商")
        return resolved

    async def analyze_image_for_recognition(self, image_base64: str, character_name: str = "",
                                            provider_id: Optional[str] = None) -> str:
        """
        分析图片用于识别匹配（统一入口，认识自己/认识角色/自动识别都走这里）

        Args:
            image_base64: 图片的 base64 编码
            character_name: 角色名称（可选，用于认识自己时留空）
            provider_id: 图像识别提供商 ID（可选，默认使用配置的视觉模型）

        Returns:
            特征描述文本，无人物或失败时返回空字符串
        """
        chat_provider_id = self._resolve_provider(provider_id)

        name_hint = f"（角色名：{character_name}）" if character_name else ""
        prompt = f"角色提示{name_hint}\n\n" + _FEATURE_EXTRACTION_PROMPT.format(
            no_person_marker=NO_PERSON_MARKER
        )

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=chat_provider_id,
                prompt=prompt,
                image_urls=[image_base64]
            )
            description = (resp.completion_text or "").strip()
            logger.info(f"[角色认知] 识别分析结果: {description[:100]}...")
            return description
        except Exception as e:
            logger.error(f"[角色认知] 识别分析失败: {e}")
            return ""

    async def analyze_self_image(self, image_base64: str, provider_id: Optional[str] = None) -> str:
        """
        分析自己的形象图片，提取特征（统一走 analyze_image_for_recognition）

        Args:
            image_base64: 图片的 base64 编码
            provider_id: 图像识别提供商 ID（可选）

        Returns:
            特征描述文本
        """
        return await self.analyze_image_for_recognition(
            image_base64, character_name="", provider_id=provider_id
        )

    async def analyze_character_image(self, image_base64: str, character_name: str = "",
                                      provider_id: Optional[str] = None) -> str:
        """
        分析角色形象图片，提取特征（统一走 analyze_image_for_recognition）

        Args:
            image_base64: 图片的 base64 编码
            character_name: 角色名称
            provider_id: 图像识别提供商 ID（可选）

        Returns:
            特征描述文本
        """
        return await self.analyze_image_for_recognition(
            image_base64, character_name=character_name, provider_id=provider_id
        )

    async def check_if_image_has_person(self, image_base64: str,
                                        provider_id: Optional[str] = None) -> bool:
        """
        检测图片中是否有人物或角色

        Args:
            image_base64: 图片的 base64 编码
            provider_id: 图像识别提供商 ID（可选）

        Returns:
            是否检测到人物/角色
        """
        chat_provider_id = self._resolve_provider(provider_id)

        prompt = "这张图片中是否有人物或动漫角色？请只回答'是'或'否'，不要回答其他内容。"

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=chat_provider_id,
                prompt=prompt,
                image_urls=[image_base64]
            )
            answer = (resp.completion_text or "").strip()
            has_person = "是" in answer
            logger.info(f"[角色认知] 人物检测结果: {answer} -> {has_person}")
            return has_person
        except Exception as e:
            logger.error(f"[角色认知] 人物检测失败: {e}")
            return False

    async def analyze_image_content(self, image_base64: str,
                                    provider_id: Optional[str] = None) -> str:
        """
        分析图片内容（用于自然对话）

        Args:
            image_base64: 图片的 base64 编码
            provider_id: 图像识别提供商 ID（可选）

        Returns:
            图片内容描述
        """
        chat_provider_id = self._resolve_provider(provider_id)

        prompt = """用户发送了一张图片。请描述图片的主要内容，用于后续对话理解。请根据图片内容进行简要分析。"""

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=chat_provider_id,
                prompt=prompt,
                image_urls=[image_base64]
            )
            description = (resp.completion_text or "").strip()
            logger.info(f"[角色认知] 图片内容分析: {description[:100]}...")
            return description
        except Exception as e:
            logger.error(f"[角色认知] 图片内容分析失败: {e}")
            return ""

    async def analyze_image_detail(self, image_base64: str,
                                   provider_id: Optional[str] = None) -> str:
        """
        详细分析图片内容（用于匹配成功时的详细描述）

        Args:
            image_base64: 图片的 base64 编码
            provider_id: 图像识别提供商 ID（可选）

        Returns:
            详细图片描述
        """
        chat_provider_id = self._resolve_provider(provider_id)

        prompt = """请详细描述这张图片的内容，包括：
1. 场景和环境（在哪里、背景是什么）
2. 人物的动作和姿态（正在做什么）
3. 人物的表情和神态
4. 其他重要细节

请客观描述，不要遗漏重要信息。"""

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=chat_provider_id,
                prompt=prompt,
                image_urls=[image_base64]
            )
            description = (resp.completion_text or "").strip()
            logger.info(f"[角色认知] 图片详细分析: {description[:100]}...")
            return description
        except Exception as e:
            logger.error(f"[角色认知] 图片详细分析失败: {e}")
            return ""

    async def extract_color_features(self, feature_desc: str,
                                     provider_id: Optional[str] = None) -> Dict[str, str]:
        """
        从特征描述中提取完整特征（发色、眼白颜色、眼瞳颜色、种族特征）

        这是纯文本任务，主模型支持多模态时由主模型完成，否则使用配置的视觉模型。

        Args:
            feature_desc: 角色特征描述文本
            provider_id: 用于结构化提取的模型提供商 ID（可选）

        Returns:
            {"hair_color": "银白色", "eye_white_color": "白色", "eye_pupil_color": "紫色", "racial_features": "猫耳,尾巴"} 或 {}
        """
        if not feature_desc:
            return {}

        # 快速路径：结构化特征文本可直接正则解析，避免再调用一次模型
        parsed = parse_color_features_from_text(feature_desc)
        if parsed.get("hair_color") or parsed.get("eye_pupil_color"):
            logger.debug(f"[角色认知] 特征结构化解析: {parsed}")
            return parsed

        # 用于结构化特征提取的提供商
        result = {
            "hair_color": "",
            "eye_white_color": "",
            "eye_pupil_color": "",
            "racial_features": ""
        }

        feature_provider_id = provider_id or self.vision_provider_id
        if not feature_provider_id:
            logger.warning("[角色认知] 未配置可用的模型，跳过特征结构化提取，使用降级方案")
            return await self._extract_color_features_simple(feature_desc)

        try:
            prompt = f"""根据以下角色描述，提取角色的各项特征：

描述：
{feature_desc}

请用以下JSON格式返回（注意区分眼白颜色和眼瞳颜色）：
{{
    "hair_color": "发色（如银白色、黑色等，如有渐变或挑染请完整描述）",
    "eye_white_color": "眼白颜色（通常是白色，特殊角色可能是其他颜色）",
    "eye_pupil_color": "眼瞳/虹膜颜色（如紫色、蓝色等，异色瞳请说明左右眼颜色）",
    "racial_features": "种族特征（非人类特征，如猫耳、龙角、尾巴等，没有则填'无'）"
}}

只返回一个 JSON 对象，不要输出任何解释、Markdown 代码块或额外文字。如果无法确定某项特征，使用空字符串""
"""
            resp = await self.context.llm_generate(
                chat_provider_id=feature_provider_id,
                prompt=prompt
            )
            import json
            try:
                json_str = (resp.completion_text or "").strip()
                # 提取JSON部分
                if "{" in json_str and "}" in json_str:
                    json_str = json_str[json_str.find("{"):json_str.rfind("}")+1]
                extracted = json.loads(json_str)

                # 兼容旧格式
                if extracted.get("eye_color") and not extracted.get("eye_pupil_color"):
                    extracted["eye_pupil_color"] = extracted["eye_color"]

                if extracted.get("hair_color"):
                    result["hair_color"] = extracted["hair_color"]
                if extracted.get("eye_white_color"):
                    result["eye_white_color"] = extracted["eye_white_color"]
                if extracted.get("eye_pupil_color"):
                    result["eye_pupil_color"] = extracted["eye_pupil_color"]
                if extracted.get("racial_features"):
                    result["racial_features"] = extracted["racial_features"]

            except Exception as e:
                logger.warning(f"[角色认知] JSON解析失败: {e}")
                # 降级到简单的颜色提取逻辑
                result = await self._extract_color_features_simple(feature_desc)
        except Exception as e:
            logger.warning(f"[角色认知] 颜色特征提取失败: {e}")
            # 降级到简单的颜色提取逻辑
            result = await self._extract_color_features_simple(feature_desc)

        logger.info(f"[角色认知] 特征提取结果: {result}")
        return result

    async def _extract_color_features_simple(self, feature_desc: str) -> Dict[str, str]:
        """
        简单的特征提取逻辑（降级方案）

        Args:
            feature_desc: 角色特征描述文本

        Returns:
            特征字典
        """
        result = {
            "hair_color": "",
            "eye_white_color": "",
            "eye_pupil_color": "",
            "racial_features": ""
        }
        desc_lower = feature_desc.lower()

        # 颜色词汇
        colors = {
            "金": ["金色", "金黄色", "金发", "淡金", "浅金"],
            "银": ["银色", "银白色", "银发", "银灰"],
            "黑": ["黑色", "乌黑", "漆黑", "黑发"],
            "白": ["白色", "白发", "雪白"],
            "蓝": ["蓝色", "天蓝", "蔚蓝", "蓝发", "蓝眼"],
            "红": ["红色", "绯红", "红发", "赤红"],
            "粉": ["粉色", "粉红", "粉发"],
            "紫": ["紫色", "紫发", "紫眼", "深紫"],
            "绿": ["绿色", "绿发", "绿眼", "碧绿"],
            "棕": ["棕色", "棕发", "褐发", "咖啡色"],
            "灰": ["灰色", "灰发", "银灰"]
        }

        # 种族特征关键词
        racial_keywords = [
            "猫耳", "狗耳", "兔耳", "狐耳", "兽耳",
            "龙角", "恶魔角", "独角", "角",
            "尾巴", "猫尾", "狐尾", "兔尾",
            "翅膀", "天使翼", "恶魔翼",
            "兽人", "人鱼", "精灵", "妖精"
        ]

        # 提取发色
        for color_key, color_variants in colors.items():
            for variant in color_variants:
                if variant in desc_lower:
                    if "发" in variant or "发色" in desc_lower:
                        result["hair_color"] = variant
                        break
                    elif not result["hair_color"]:
                        result["hair_color"] = variant

        # 提取眼瞳颜色
        eye_keywords = ["瞳", "瞳色", "虹膜", "眼瞳"]
        for color_key, color_variants in colors.items():
            for variant in color_variants:
                if variant in desc_lower:
                    variant_pos = desc_lower.find(variant)
                    if variant_pos != -1:
                        start = max(0, variant_pos - 30)
                        end = min(len(desc_lower), variant_pos + 30)
                        context = desc_lower[start:end]
                        if any(keyword in context for keyword in eye_keywords):
                            result["eye_pupil_color"] = variant
                            break

        # 默认眼白颜色为白色
        result["eye_white_color"] = "白色"

        # 提取种族特征
        found_features = []
        for keyword in racial_keywords:
            if keyword in desc_lower:
                found_features.append(keyword)
        if found_features:
            result["racial_features"] = ",".join(found_features)

        # 兼容旧格式：如果没有提取到眼瞳颜色，尝试从 eye_color 字段提取
        if not result["eye_pupil_color"] and "眼" in desc_lower:
            for color_key, color_variants in colors.items():
                for variant in color_variants:
                    if variant in desc_lower:
                        result["eye_pupil_color"] = variant
                        break
                if result["eye_pupil_color"]:
                    break

        return result

    def calculate_feature_similarity(self, feature1: str, feature2: str) -> float:
        """
        计算两个特征字符串的相似度 (0-1)
        支持种族特征的多特征对比（如"猫耳,尾巴"）

        Args:
            feature1: 特征1
            feature2: 特征2

        Returns:
            相似度 (0-1)
        """
        if not feature1 or not feature2:
            return 0.0

        feature1_lower = feature1.lower()
        feature2_lower = feature2.lower()

        # 完全相同
        if feature1_lower == feature2_lower:
            return 1.0

        # 对于种族特征，检查是否有重叠的特征
        if "," in feature1_lower or "," in feature2_lower:
            features1 = set(f.strip() for f in feature1_lower.split(","))
            features2 = set(f.strip() for f in feature2_lower.split(","))

            # 计算交集比例
            intersection = features1 & features2
            union = features1 | features2

            if not union:
                return 0.0

            # 如果有交集，返回较高相似度
            if intersection:
                return len(intersection) / len(union)

        # 检查是否包含关系
        if feature1_lower in feature2_lower or feature2_lower in feature1_lower:
            return 0.8

        # 种族特征相似映射
        similar_features = [
            (["猫耳", "兽耳"], 0.7),
            (["狗耳", "兽耳"], 0.7),
            (["兔耳", "兽耳"], 0.7),
            (["狐耳", "兽耳"], 0.7),
            (["龙角", "角"], 0.8),
            (["恶魔角", "角"], 0.8),
            (["猫尾", "尾巴"], 0.8),
            (["狐尾", "尾巴"], 0.8),
            (["兔尾", "尾巴"], 0.8),
        ]

        for group, similarity in similar_features:
            if any(f in feature1_lower for f in group) and any(f in feature2_lower for f in group):
                return similarity

        return 0.0

    def calculate_color_similarity(self, color1: str, color2: str) -> float:
        """
        计算两个颜色的相似度 (0-1)

        支持多色描述（异色瞳、渐变、挑染）：取两段描述中出现的所有色系做交集比较，
        并把"橙黄 / 琥珀 / 橘"这类近义色系归并到同一色系，避免同一角色换个画师
        就被描述成不同颜色而判定失败。

        评分规则：
        - 完全相同 1.0
        - 色系集合一致 0.9
        - 存在共同色系 0.8（如"银白色"与"白色"、"红色略带橙调"与"橙黄色"）
        - 只有相关色系 0.7（如蓝-紫、白-银）
        - 无关 0.3

        Args:
            color1: 颜色1
            color2: 颜色2

        Returns:
            相似度 (0-1)
        """
        if not color1 or not color2:
            return 0.0

        color1_lower = color1.lower()
        color2_lower = color2.lower()

        # 完全相同
        if color1_lower == color2_lower:
            return 1.0

        # 颜色词 -> 色系（使用词根匹配，因此"金黄色"归属金系、"橙黄色"归属橙/黄系）
        color_families = {
            "金": ["金", "亚麻金"],
            "银": ["银"],
            "黑": ["黑", "乌黑", "漆黑"],
            "白": ["白", "雪白", "洁白"],
            "蓝": ["蓝", "靛", "藏青"],
            "红": ["红", "绯", "赤", "酒红"],
            "粉": ["粉", "桃红", "玫瑰"],
            "紫": ["紫", "紫罗兰", "丁香"],
            "绿": ["绿", "碧", "青绿"],
            "棕": ["棕", "褐", "咖啡色", "茶色", "栗", "巧克力"],
            "灰": ["灰"],
            "橙": ["橙", "橘", "琥珀"],
            "黄": ["黄", "柠"],
        }

        families1 = {family for family, variants in color_families.items()
                     if any(variant in color1_lower for variant in variants)}
        families2 = {family for family, variants in color_families.items()
                     if any(variant in color2_lower for variant in variants)}

        if not families1 or not families2:
            return 0.3

        # 色系完全一致
        if families1 == families2:
            return 0.9

        # 存在共同色系（多色描述下只要有一项吻合即可）
        if families1 & families2:
            return 0.8

        # 相关色系（如金-棕、蓝-紫、白-银）
        related_groups = (
            ("金", "棕"), ("金", "黄"), ("金", "橙"), ("蓝", "紫"), ("红", "粉"),
            ("红", "橙"), ("橙", "棕"), ("橙", "黄"), ("黑", "灰"), ("白", "银"),
            ("绿", "黄"), ("绿", "蓝"), ("紫", "粉"), ("棕", "黄"),
        )
        for family_a, family_b in related_groups:
            if (family_a in families1 and family_b in families2) or \
                    (family_b in families1 and family_a in families2):
                return 0.7

        # 完全不相关
        return 0.3

    # ==================== 图片处理工具方法 ====================

    async def resolve_image_data(self, img_url_or_path: str) -> Optional[bytes]:
        """
        解析图片数据

        Args:
            img_url_or_path: 图片URL或路径

        Returns:
            图片字节数据
        """
        # file:// 协议
        if img_url_or_path.startswith("file://"):
            file_path = img_url_or_path[7:]
            while file_path.startswith('/'):
                file_path = file_path[1:]
            file_path = '/' + file_path if not file_path.startswith('/') else file_path
            if Path(file_path).exists():
                try:
                    with open(file_path, "rb") as f:
                        return f.read()
                except Exception as e:
                    logger.error(f"[角色认知] 读取本地文件失败: {e}")
                    return None
            return None

        # 本地路径
        file_path = Path(img_url_or_path)
        if file_path.exists():
            try:
                with open(file_path, "rb") as f:
                    return f.read()
            except Exception as e:
                logger.error(f"[角色认知] 读取本地文件失败: {e}")
                return None

        # HTTP URL
        if img_url_or_path.startswith(("http://", "https://")):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(img_url_or_path, timeout=30) as resp:
                        if resp.status == 200:
                            return await resp.read()
                        else:
                            logger.error(f"[角色认知] 下载失败 HTTP {resp.status}")
                            return None
            except Exception as e:
                logger.error(f"[角色认知] 下载异常: {e}")
                return None
        return None

    def image_bytes_to_base64(self, image_data: bytes, ext: str = ".jpg") -> str:
        """
        将图片字节数据转换为 base64 编码

        Args:
            image_data: 图片字节数据
            ext: 文件扩展名

        Returns:
            base64 编码的图片字符串
        """
        base64_str = base64.b64encode(image_data).decode("utf-8")
        mime = "image/jpeg" if ext in ['.jpg', '.jpeg'] else "image/png"
        return f"data:{mime};base64,{base64_str}"

    def save_temp_image(self, image_data: bytes) -> Optional[Path]:
        """
        保存临时图片

        Args:
            image_data: 图片字节数据

        Returns:
            临时文件路径
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"character_recog_{timestamp}.jpg"
            filepath = self.temp_dir / filename
            with open(filepath, "wb") as f:
                f.write(image_data)
            logger.info(f"[角色认知] 临时图片已保存: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"[角色认知] 保存临时图片失败: {e}")
            return None

    def cleanup_temp_file(self, filepath: Path):
        """
        清理临时文件

        Args:
            filepath: 临时文件路径
        """
        try:
            if filepath.exists():
                filepath.unlink()
                logger.info(f"[角色认知] 临时文件已删除: {filepath}")
        except Exception as e:
            logger.error(f"[角色认知] 删除临时文件失败: {e}")

    def get_image_url_from_component(self, comp: Image) -> Optional[str]:
        """
        从消息组件中获取图片URL

        Args:
            comp: 图片消息组件

        Returns:
            图片URL或路径
        """
        if hasattr(comp, 'url') and comp.url:
            return comp.url
        if hasattr(comp, 'file') and comp.file:
            return comp.file
        return None
