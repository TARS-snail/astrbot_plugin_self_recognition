"""
视觉路由模块
负责判断主模型（当前会话使用的聊天模型）是否支持多模态，
从而决定图片识别由主模型直接完成，还是交给独立配置的视觉模型。
"""
from typing import Optional, Tuple

from astrbot.api import logger

# AstrBot 中图片模态的标识
IMAGE_MODALITY = "image"


def provider_supports_image(provider) -> bool:
    """
    判断提供商是否支持图片输入

    AstrBot 的约定：modalities 为 None 或空列表时表示"未配置"，
    出于向后兼容视为支持全部模态（与核心 _provider_supports_modality 一致）。

    Args:
        provider: AstrBot Provider 实例（可为 None）

    Returns:
        是否支持图片输入
    """
    if provider is None:
        return False

    provider_config = getattr(provider, "provider_config", None)
    if not isinstance(provider_config, dict):
        # 无法读取模态配置（例如旧版本 AstrBot），保守起见视为不支持
        return False

    modalities = provider_config.get("modalities", None)
    if modalities is None or modalities == []:
        # 未配置模态信息，按 AstrBot 约定视为支持
        return True
    if not isinstance(modalities, (list, tuple, set)):
        return True

    return IMAGE_MODALITY in modalities


async def get_main_provider_id(context, umo: str) -> str:
    """
    获取当前会话使用的主模型提供商 ID

    Args:
        context: AstrBot Context
        umo: unified_msg_origin

    Returns:
        提供商 ID，获取失败时返回空字符串
    """
    try:
        return await context.get_current_chat_provider_id(umo) or ""
    except Exception as e:
        logger.warning(f"[角色认知] 获取当前主模型失败: {e}")
        return ""


def main_provider_supports_image(context, provider_id: str) -> bool:
    """
    判断指定主模型是否支持多模态（图片输入）

    Args:
        context: AstrBot Context
        provider_id: 主模型提供商 ID

    Returns:
        是否支持图片输入
    """
    if not provider_id:
        return False
    try:
        provider = context.get_provider_by_id(provider_id)
    except Exception as e:
        logger.warning(f"[角色认知] 读取主模型能力失败: {e}")
        return False
    return provider_supports_image(provider)


async def get_main_model_info(context, umo: str) -> Tuple[str, bool]:
    """
    获取当前会话主模型的信息

    Args:
        context: AstrBot Context
        umo: unified_msg_origin

    Returns:
        (主模型提供商 ID, 是否支持图片输入)
    """
    provider_id = await get_main_provider_id(context, umo)
    return provider_id, main_provider_supports_image(context, provider_id)


async def resolve_vision_provider_id(
    context,
    umo: str,
    configured_provider_id: str = "",
    prefer_main_model: bool = True,
) -> str:
    """
    解析实际用于图像识别的提供商 ID

    当主模型支持多模态且开启 prefer_main_model 时，直接使用主模型，
    不再需要单独配置的视觉模型；否则回退到配置的视觉模型。

    Args:
        context: AstrBot Context
        umo: unified_msg_origin
        configured_provider_id: 插件配置的视觉模型提供商 ID
        prefer_main_model: 是否优先使用多模态主模型

    Returns:
        用于图像识别的提供商 ID，均不可用时返回空字符串
    """
    main_provider_id = await get_main_provider_id(context, umo)

    if prefer_main_model and main_provider_id and main_provider_supports_image(context, main_provider_id):
        logger.debug(f"[角色认知] 主模型 {main_provider_id} 支持多模态，直接使用主模型识图")
        return main_provider_id

    if configured_provider_id:
        return configured_provider_id

    return main_provider_id
