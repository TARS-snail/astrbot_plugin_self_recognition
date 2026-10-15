"""
提示词锚定模块

统一构建"视觉锚定"提示词，并提供回复格式守卫，确保图片消息的回复：
1. 符合锚定格式（第一人称、真实见闻视角、保持人设与长度习惯）
2. 不泄漏内部信息（不出现"图片/照片/截图"等字样，不复述特征描述，不输出分析标签）

锚定格式说明：
- 【视觉锚定】声明模型"亲眼看到"了画面，是锚定的核心
- 【回复锚定】用编号规则强约束输出格式，规则必须简短、明确、可检查
- 回复格式守卫在模型违反锚定时自动重写一次，仍不达标则做确定性清理
"""
import re
from typing import Optional

from astrbot.api import logger

# 禁止出现的"元信息"词汇：模型一旦说出这些词，就说明它意识到自己是在处理一张图片
_META_WORD_PATTERN = re.compile(
    r"(图片|照片|截图|图像|相片|你发的图|你发送的图|发送的图|这张图|那张图|看到的图|收到.{0,4}图)"
)

# "收到…图"类表述，兜底清理时替换为"看到"
_RECEIVED_IMAGE_PATTERN = re.compile(r"收到.{0,4}图(片)?")

# 兜底清理时的词汇替换表（长词在前，避免被短词先替换）
_META_WORD_REPLACEMENTS = (
    ("你发的图片", "眼前这个画面"),
    ("你发送的图", "眼前这个画面"),
    ("发送的图", "眼前这个画面"),
    ("看到的图", "眼前的画面"),
    ("这张图", "这画面"),
    ("那张图", "那画面"),
    ("图片", "画面"),
    ("照片", "画面"),
    ("截图", "画面"),
    ("图像", "画面"),
    ("相片", "画面"),
)

# 视觉模型的特征提取标签，模型不应把它们复述出来
_ANALYSIS_TAG_PATTERN = re.compile(
    r"(【发色】|【发型】|【眼白颜色】|【眼瞳颜色】|【呆毛】|【种族特征】)"
)

# 过长回复的判定阈值（超出视为不符合"简短回复"的格式要求）
_LONG_REPLY_CHARS = 220

_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？!?\n])")


def build_vision_prompt(
    *,
    observation: str = "",
    subject_line: str = "",
    user_text: str = "",
    recent_context: str = "",
    multimodal: bool = False,
) -> str:
    """
    构建强锚定的视觉回复提示词

    Args:
        observation: 视觉模型对画面的描述（非多模态主模型时使用）
        subject_line: 对画面主体的判定结论，如"你认出画面中的人物就是你自己"
        user_text: 用户随图片发送的文本
        recent_context: 最近的对话上下文
        multimodal: 主模型是否直接看到了图片（True 时不转述描述，直接使用图片）

    Returns:
        可直接传给 llm_generate 的提示词
    """
    if multimodal:
        # 主模型支持多模态：图片已作为视觉输入直接传给主模型，无需转述
        anchor_section = (
            "【视觉锚定 · 不可违反】\n"
            "用户刚刚发来一张图片，这张图片已经作为最新的视觉输入直接提供给你，"
            "你可以亲眼看到它，不需要任何人的转述。"
        )
    else:
        observation = observation or "（画面有些模糊，暂时没能看清更多细节）"
        anchor_section = (
            "【视觉锚定 · 不可违反】\n"
            "你刚刚亲眼看到了下面这段画面。这是你本人的真实见闻，不是别人转述给你的文字，"
            "也不是用户发来的消息内容。\n"
            "<<<画面\n"
            f"{observation}\n"
            "画面>>>"
        )

    if subject_line:
        anchor_section += f"\n{subject_line}"

    sections = [anchor_section, _reply_rules()]

    if recent_context:
        sections.append(f"【最近的对话上下文】\n{recent_context}")

    if user_text:
        sections.append(f'用户对你说："{user_text}"')

    sections.append("现在只输出你要说的那句话本身，不要任何前缀、标签或格式标记。")

    return "\n\n".join(sections)


def _reply_rules() -> str:
    """回复锚定规则（所有回复路径共用）"""
    return (
        "【回复锚定 · 不可违反】\n"
        "1. 直接用第一人称自然回应，语气、句式、称呼习惯必须与你之前的所有回复完全一致。\n"
        "2. 回复长度与你平时的回复保持一致（通常 1~3 句话），不要分段、不要罗列、不要长篇描述。\n"
        '3. 严禁出现"图片""照片""截图""图像"等字样，不要说自己"收到/看到了图片"，就当你身临其境。\n'
        "4. 严禁复述、翻译或引用上面【画面】里的描述文字，严禁输出【发色】这类标签或任何分析格式。\n"
        "5. 用户没有额外问你什么时，就针对眼前的场景自然说一句反应即可。"
    )


def find_anchor_violation(reply: str) -> Optional[str]:
    """
    检查回复是否违反锚定格式

    Args:
        reply: 模型生成的回复

    Returns:
        违规原因（用于日志与重写提示），合规时返回 None
    """
    if not reply or not reply.strip():
        return None

    meta_match = _META_WORD_PATTERN.search(reply)
    if meta_match:
        return f"出现了禁止的词汇「{meta_match.group(0)}」"

    tag_match = _ANALYSIS_TAG_PATTERN.search(reply)
    if tag_match:
        return f"复述了特征分析标签「{tag_match.group(0)}」"

    if len(reply.strip()) > _LONG_REPLY_CHARS:
        return f"回复过长（{len(reply.strip())} 字，超过 {_LONG_REPLY_CHARS} 字）"

    return None


def _has_forbidden_content(text: str) -> bool:
    """回复中是否包含禁止的元信息词汇或特征分析标签"""
    if not text:
        return False
    return bool(_META_WORD_PATTERN.search(text) or _ANALYSIS_TAG_PATTERN.search(text))


async def enforce_anchored_reply(
    context,
    provider_id: str,
    reply: str,
    conversation_id: str = "",
) -> str:
    """
    回复格式守卫：违反锚定格式时重写一次，仍不达标则做确定性清理

    Args:
        context: AstrBot Context
        provider_id: 用于重写的聊天模型提供商 ID
        reply: 模型原始回复
        conversation_id: 当前对话的 cid（UUID，可空；不能用 `unified_msg_origin`）

    Returns:
        处理后的回复
    """
    violation = find_anchor_violation(reply)
    if not violation:
        return reply

    logger.info(f"[角色认知] 回复不符合锚定格式（{violation}），尝试重写")

    candidates = [reply]

    if provider_id:
        try:
            llm_resp = await context.llm_generate(
                chat_provider_id=provider_id,
                prompt=_build_rewrite_prompt(reply, violation),
                **({"conversation_id": conversation_id} if conversation_id else {}),
            )
            rewritten = (llm_resp.completion_text or "").strip()
            if rewritten and not find_anchor_violation(rewritten):
                logger.info("[角色认知] 锚定重写成功")
                return rewritten
            if rewritten:
                logger.warning(f"[角色认知] 锚定重写后仍不合规: {find_anchor_violation(rewritten)}")
                candidates.append(rewritten)
        except Exception as e:
            logger.error(f"[角色认知] 锚定重写失败: {e}")

    # 确定性清理：分别清理原始回复与重写结果，取仍可用的一条
    cleaned = [_clean_violating_reply(candidate) for candidate in candidates]
    cleaned = [c for c in cleaned if c and not _has_forbidden_content(c)]

    if cleaned:
        # 只有"过长"属于可以保留的软违规，此时取更短的一条
        best = min(cleaned, key=len) if "过长" in violation else max(cleaned, key=len)
        if best != reply.strip():
            logger.info("[角色认知] 已对回复做确定性清理")
        return best

    return reply.strip()


def _build_rewrite_prompt(reply: str, violation: str) -> str:
    """构建重写提示词"""
    return (
        f"你上一次的回复违反了视觉锚定的格式要求（{violation}）。\n"
        "请重写下面这句话，重写时必须满足：\n"
        '1. 不得出现"图片""照片""截图""图像"等字样；\n'
        "2. 不得复述画面描述，不得输出【发色】这类标签或任何分析格式；\n"
        "3. 保持原有的语气、称呼习惯和第一人称视角；\n"
        "4. 长度与之前的回复保持一致或更短，不要分段；\n"
        "5. 只输出重写后的内容，不要任何解释、前缀或格式标记。\n\n"
        f"原回复：{reply}"
    )


def _clean_violating_reply(reply: str) -> str:
    """
    确定性清理：删除包含违规内容的句子；所有句子都违规时退化为词汇替换

    保证清理后的文本不再包含"图片/照片/截图"等字样与特征分析标签。
    """
    if not reply or not reply.strip():
        return ""
    if not _has_forbidden_content(reply):
        return reply.strip()

    kept = [
        sentence
        for sentence in _SENTENCE_SPLIT_PATTERN.split(reply)
        if sentence.strip()
        and not _META_WORD_PATTERN.search(sentence)
        and not _ANALYSIS_TAG_PATTERN.search(sentence)
    ]
    cleaned = "".join(kept).strip()
    if cleaned:
        return cleaned

    # 每一句都违规：退化为词汇替换
    fallback = _ANALYSIS_TAG_PATTERN.sub("", reply)
    fallback = _RECEIVED_IMAGE_PATTERN.sub("看到", fallback)
    for word, replacement in _META_WORD_REPLACEMENTS:
        fallback = fallback.replace(word, replacement)
    return _META_WORD_PATTERN.sub("", fallback).strip()
