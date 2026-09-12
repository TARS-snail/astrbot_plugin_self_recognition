"""
角色识别模块

把"分组检索 → 多原型颜色校验 → 匹配后强化"整合成一条统一的识别流程，
取代原先"先查自己、再查角色"的两次独立检索：

1. 分组检索：同一角色的多条原型只占一个候选名额，避免某个角色的记录霸榜
2. 多原型校验：逐个原型做颜色校验，任一角度通过即认为匹配（支持多角度识别）
3. 匹配后强化：高置信度匹配时把当前看到的特征作为该角色的新角度写入记忆，
   使同一个角色在不同画师/不同角度下的识别能力逐步增强（近似在线学习）
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

from astrbot.api import logger

from .image_processor import (
    ImageProcessor,
    feature_indicates_no_person,
    parse_color_features_from_text,
)
from .milvus_manager import MilvusManager


@dataclass
class MatchResult:
    """识别结果"""

    character_type: str          # "self" 或 "character"
    character_name: str          # 自身形象为空字符串
    features: str                # 命中原型的特征描述
    score: float                 # 该角色的最高相似度
    prototype_id: int = None     # 命中的原型 id
    prototype_total: int = 0     # 该角色当前的原型总数
    persona_id: str = ""
    verified: bool = False       # 是否通过了颜色校验（未校验时为 False）

    @property
    def is_self(self) -> bool:
        return self.character_type == "self"

    @property
    def label(self) -> str:
        return "自己" if self.is_self else (self.character_name or "未知角色")


class CharacterRecognizer:
    """角色识别器"""

    def __init__(self, context, milvus_manager: MilvusManager, image_processor: ImageProcessor,
                 config: dict = None):
        """
        初始化识别器

        Args:
            context: AstrBot Context
            milvus_manager: Milvus管理器
            image_processor: 图片处理器
            config: 插件配置
        """
        self.context = context
        self.milvus_manager = milvus_manager
        self.image_processor = image_processor
        config = config or {}

        # 检索参数：最多比较多少个角色分组、每个角色取多少条原型做校验
        self.max_groups = 8
        self.group_size = 3

        # 强化（在线学习）参数
        self.reinforce_on_match = config.get("reinforce_on_match", True)
        self.reinforce_min_score = config.get("reinforce_min_score", 0.92)
        self.dedupe_similarity_threshold = config.get("dedupe_similarity_threshold", 0.97)
        self.max_prototypes = config.get("max_prototypes_per_character", 12) or 0

    async def recognize(self, session_id: str, feature_desc: str, query_vec: List[float] = None,
                        current_colors: Dict[str, str] = None,
                        provider_id: str = None) -> Optional[MatchResult]:
        """
        识别图片中的角色

        Args:
            session_id: 会话ID
            feature_desc: 当前图片的特征描述
            query_vec: 特征描述向量（已计算时传入，避免重复调用向量模型）
            current_colors: 当前图片的颜色特征（已计算时传入）
            provider_id: 结构化特征提取使用的模型提供商

        Returns:
            命中的 MatchResult，未匹配到返回 None
        """
        if not feature_desc or feature_indicates_no_person(feature_desc):
            return None

        if current_colors is None:
            current_colors = await self.image_processor.extract_color_features(
                feature_desc, provider_id=provider_id
            )

        if not query_vec:
            query_vec = await self.milvus_manager.get_embedding(feature_desc)
        if not query_vec:
            logger.warning("[角色认知] 无法获取查询向量，跳过识别")
            return None

        groups = await self.milvus_manager.search_grouped(
            query_vec, session_id, max_groups=self.max_groups, group_size=self.group_size
        )
        if not groups:
            logger.info("[角色认知] 未匹配到任何已认知形象")
            return None

        result = self._pick_match(groups, current_colors)
        if not result:
            logger.info("[角色认知] 候选角色均未通过颜色校验")
            return None

        logger.info(
            f"[角色认知] 识别成功: {result.label}, 相似度 {result.score:.4f}, "
            f"颜色校验={'通过' if result.verified else '跳过'}"
        )

        if self.reinforce_on_match and result.verified and result.score >= self.reinforce_min_score:
            await self.reinforce(session_id, result, feature_desc, query_vec)

        return result

    def _pick_match(self, groups: List[Dict], current_colors: Dict[str, str]) -> Optional[MatchResult]:
        """
        从分组检索结果中挑出第一个通过颜色校验的角色

        Args:
            groups: search_grouped 的返回值（按 best_score 降序）
            current_colors: 当前图片的颜色特征

        Returns:
            MatchResult 或 None
        """
        for group in groups:
            if group.get("best_score", 0.0) < self.image_processor.similarity_threshold:
                continue

            label = group.get("character_name") or "自己"
            prototypes = group.get("prototypes") or []
            passed_prototype = None
            verified = False

            # 逐个原型校验：任一角度通过即认为匹配（同一角色的多个角度互为兜底）
            for prototype in prototypes:
                if prototype.get("score", 0.0) < self.image_processor.similarity_threshold:
                    continue

                stored_colors = parse_color_features_from_text(prototype.get("text") or "")
                if not (stored_colors.get("hair_color") or stored_colors.get("eye_pupil_color")):
                    # 旧格式记录拿不到颜色特征，退回"跳过颜色校验"的老行为
                    logger.warning(f"[角色认知] {label} 原型的颜色特征无法解析，跳过颜色校验")
                    passed_prototype = prototype
                    verified = False
                    break

                if self._verify_color_features(current_colors or {}, stored_colors, label):
                    passed_prototype = prototype
                    verified = True
                    break

            if passed_prototype is None:
                continue

            return MatchResult(
                character_type=group.get("character_type") or "",
                character_name=group.get("character_name") or "",
                features=passed_prototype.get("text") or "",
                score=group.get("best_score", 0.0),
                prototype_id=passed_prototype.get("id"),
                prototype_total=len(prototypes),
                persona_id=passed_prototype.get("persona_id") or "",
                verified=verified,
            )
        return None

    async def reinforce(self, session_id: str, result: MatchResult, feature_desc: str,
                        query_vec: List[float]) -> bool:
        """
        匹配成功后强化记忆：把当前特征作为该角色的新角度写入

        已存在相同角度时跳过；原型数量达到上限时替换最早的一条。
        写入复用查询向量，不额外调用向量模型。

        Args:
            session_id: 会话ID
            result: 识别结果
            feature_desc: 当前图片的特征描述
            query_vec: 当前特征向量

        Returns:
            是否写入了新原型
        """
        try:
            prototypes = await self.milvus_manager.query_prototypes(
                session_id, result.character_type, result.character_name, with_embedding=True
            )
            if not prototypes:
                return False

            best_similarity = 0.0
            for prototype in prototypes:
                embedding = prototype.get("embedding")
                if embedding:
                    best_similarity = max(best_similarity, self._cosine(query_vec, embedding))

            if best_similarity >= self.dedupe_similarity_threshold:
                logger.info(f"[角色认知] 强化跳过：{result.label} 已有相同角度（相似度 {best_similarity:.4f}）")
                return False

            # 识别热路径不主动 flush：写入落在 growing segment 上依然可检索，避免拖慢回复
            capped = self.max_prototypes > 0 and len(prototypes) >= self.max_prototypes
            if capped:
                oldest = prototypes[0]
                await self.milvus_manager.delete_memories([oldest["id"]], flush=False)
                logger.info(f"[角色认知] {result.label} 原型已达上限 {self.max_prototypes}，替换最早的一条")

            written = await self.milvus_manager.add_memory_with_embedding(
                text=feature_desc,
                embedding=query_vec,
                session_id=session_id,
                character_type=result.character_type,
                character_name=result.character_name,
                persona_id=result.persona_id,
                flush=False
            )
            if written:
                total = self.max_prototypes if capped else len(prototypes) + 1
                logger.info(
                    f"[角色认知] 已强化 {result.label}：新增一个角度（相似度 {result.score:.4f}），"
                    f"当前共 {total} 个角度"
                )
            return written
        except Exception as e:
            logger.error(f"[角色认知] 强化记忆失败: {e}")
            return False

    async def store_prototype(self, session_id: str, feature_desc: str, character_type: str,
                              character_name: str = "") -> Dict:
        """
        教学写入（/认识自己、/认识角色 使用）

        自动去重与限流：相同角度覆盖旧记录，达到上限时替换最早的一条。

        Args:
            session_id: 会话ID
            feature_desc: 特征描述
            character_type: "self" 或 "character"
            character_name: 角色名称

        Returns:
            {"ok": bool, "action": "added|updated|replaced|failed", "count": int, "error": str}
        """
        try:
            embedding = await self.milvus_manager.get_embedding(feature_desc)
            if not embedding:
                return {"ok": False, "action": "failed", "count": 0, "error": "向量计算失败，请检查向量模型配置"}

            prototypes = await self.milvus_manager.query_prototypes(
                session_id, character_type, character_name, with_embedding=True
            )

            # 找到与本次特征最接近的已有原型
            best_similarity = 0.0
            best_prototype = None
            for prototype in prototypes:
                stored_embedding = prototype.get("embedding")
                if not stored_embedding:
                    continue
                similarity = self._cosine(embedding, stored_embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_prototype = prototype

            counts = len(prototypes)

            # 1) 相同角度：覆盖旧记录，原型数量不变
            if best_prototype and best_similarity >= self.dedupe_similarity_threshold:
                await self.milvus_manager.delete_memories([best_prototype["id"]])
                written = await self.milvus_manager.add_memory_with_embedding(
                    text=feature_desc, embedding=embedding, session_id=session_id,
                    character_type=character_type, character_name=character_name
                )
                logger.info(f"[角色认知] 角度已存在（相似度 {best_similarity:.4f}），已更新原记录")
                return {"ok": written, "action": "updated", "count": counts,
                        "error": "" if written else "写入失败"}

            # 2) 达到原型上限：替换最早的一条
            if self.max_prototypes > 0 and counts >= self.max_prototypes:
                oldest = prototypes[0]
                await self.milvus_manager.delete_memories([oldest["id"]])
                written = await self.milvus_manager.add_memory_with_embedding(
                    text=feature_desc, embedding=embedding, session_id=session_id,
                    character_type=character_type, character_name=character_name
                )
                logger.info(f"[角色认知] 原型已达上限 {self.max_prototypes}，替换最早的一条")
                return {"ok": written, "action": "replaced", "count": counts,
                        "error": "" if written else "写入失败"}

            # 3) 新角度：新增一条原型
            written = await self.milvus_manager.add_memory_with_embedding(
                text=feature_desc, embedding=embedding, session_id=session_id,
                character_type=character_type, character_name=character_name
            )
            return {"ok": written, "action": "added", "count": counts + 1,
                    "error": "" if written else "写入失败"}
        except Exception as e:
            logger.error(f"[角色认知] 教学写入失败: {e}")
            return {"ok": False, "action": "failed", "count": 0, "error": str(e)}

    def _verify_color_features(self, current: Dict[str, str], stored: Dict[str, str],
                               label: str = "") -> bool:
        """
        颜色特征验证（发色 / 眼白 / 眼瞳 / 种族特征）

        Args:
            current: 当前图片提取的颜色特征
            stored: 原型存储的颜色特征
            label: 日志标签

        Returns:
            是否通过验证
        """
        hair_similarity = 1.0
        if current.get("hair_color") and stored.get("hair_color"):
            hair_similarity = self.image_processor.calculate_color_similarity(
                current["hair_color"], stored["hair_color"]
            )

        eye_white_similarity = 1.0
        if current.get("eye_white_color") and stored.get("eye_white_color"):
            eye_white_similarity = self.image_processor.calculate_color_similarity(
                current["eye_white_color"], stored["eye_white_color"]
            )

        eye_pupil_similarity = 1.0
        if current.get("eye_pupil_color") and stored.get("eye_pupil_color"):
            eye_pupil_similarity = self.image_processor.calculate_color_similarity(
                current["eye_pupil_color"], stored["eye_pupil_color"]
            )
        elif current.get("eye_color") and stored.get("eye_color"):
            eye_pupil_similarity = self.image_processor.calculate_color_similarity(
                current["eye_color"], stored["eye_color"]
            )

        racial_similarity = 1.0
        current_racial = current.get("racial_features", "")
        stored_racial = stored.get("racial_features", "")
        if current_racial or stored_racial:
            if (current_racial and not stored_racial) or (not current_racial and stored_racial):
                if current_racial not in ["无", ""] or stored_racial not in ["无", ""]:
                    racial_similarity = 0.0
            elif current_racial and stored_racial:
                if current_racial not in ["无", ""] and stored_racial not in ["无", ""]:
                    racial_similarity = self.image_processor.calculate_feature_similarity(
                        current_racial, stored_racial
                    )

        logger.info(
            f"[角色认知] {label}特征相似度: 发色 {hair_similarity:.2f}, "
            f"眼白 {eye_white_similarity:.2f}, 眼瞳 {eye_pupil_similarity:.2f}, 种族 {racial_similarity:.2f}"
        )

        if hair_similarity < self.image_processor.hair_color_threshold:
            logger.info(f"[角色认知] {label}发色不匹配")
            return False
        if eye_white_similarity < self.image_processor.eye_white_threshold:
            logger.info(f"[角色认知] {label}眼白颜色不匹配")
            return False
        if eye_pupil_similarity < self.image_processor.eye_pupil_threshold:
            logger.info(f"[角色认知] {label}眼瞳颜色不匹配")
            return False
        if racial_similarity < self.image_processor.racial_feature_threshold:
            logger.info(f"[角色认知] {label}种族特征不匹配")
            return False

        return True

    @staticmethod
    def _cosine(vec_a: List[float], vec_b: List[float]) -> float:
        """计算两个向量的余弦相似度"""
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        if not norm_a or not norm_b:
            return 0.0
        return dot / (norm_a * norm_b)
