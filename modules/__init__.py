"""
角色认知插件子模块
"""
from .milvus_manager import MilvusManager
from .image_processor import ImageProcessor
from .vision_router import (
    get_main_model_info,
    provider_supports_image,
    resolve_vision_provider_id,
)
from .prompt_anchor import build_vision_prompt, enforce_anchored_reply
from .recognizer import CharacterRecognizer, MatchResult
from .self_recognition import SelfRecognitionHandler
from .character_recognition import CharacterRecognitionHandler
try:
    from .web_api import CharacterWebAPI
except Exception:  # 旧版本 AstrBot 缺少 astrbot.api.web
    CharacterWebAPI = None

__all__ = [
    'MilvusManager',
    'ImageProcessor',
    'CharacterRecognizer',
    'MatchResult',
    'SelfRecognitionHandler',
    'CharacterRecognitionHandler',
    'CharacterWebAPI',
]
