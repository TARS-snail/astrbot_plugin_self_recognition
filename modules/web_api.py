"""
插件 WebUI 后端接口
为管理面板 Page（pages/characters）提供角色记忆的查询与管理能力
"""
import time
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from astrbot.api import logger
from astrbot.api.web import PluginUploadFile, error_response, json_response, request

from .image_processor import feature_indicates_no_person


PLUGIN_NAME = "astrbot_plugin_self_recognition"

# Milvus 单次 query 可返回的最大结果窗口
MAX_QUERY_LIMIT = 16384

# 允许上传的图片扩展名
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}

# 合法的角色类型
VALID_CHARACTER_TYPES = {"self", "character"}

# 手动填写特征描述时的最短长度
MIN_TEXT_LENGTH = 5


class CharacterWebAPI:
    """角色管理 Page 的后端 API"""

    def __init__(self, plugin):
        """
        初始化 Web API

        Args:
            plugin: 插件实例，需提供 context / milvus_manager / image_processor / config
        """
        self.plugin = plugin

    def register_routes(self) -> None:
        """注册全部 Page 接口路由"""
        register = self.plugin.context.register_web_api
        register(f"/{PLUGIN_NAME}/characters", self.list_characters, ["GET"], "列出角色记忆")
        register(f"/{PLUGIN_NAME}/sessions", self.list_sessions, ["GET"], "列出会话统计")
        register(f"/{PLUGIN_NAME}/stats", self.get_stats, ["GET"], "角色记忆统计")
        register(f"/{PLUGIN_NAME}/characters/delete", self.delete_characters, ["POST"], "删除角色记忆")
        register(f"/{PLUGIN_NAME}/characters/rename", self.rename_character, ["POST"], "重命名角色")
        register(f"/{PLUGIN_NAME}/characters/update", self.update_character, ["POST"], "更新角色记忆")
        register(f"/{PLUGIN_NAME}/characters/add", self.add_character, ["POST"], "新增角色记忆")
        register(f"/{PLUGIN_NAME}/characters/upload", self.upload_character, ["POST"], "上传图片新增角色")
        # bridge 的 upload() 不允许 endpoint 携带 query string，Page 改用以下路径参数形式调用
        register(f"/{PLUGIN_NAME}/characters/upload/<session_id>/<character_type>", self.upload_character, ["POST"], "上传图片新增自身形象")
        register(f"/{PLUGIN_NAME}/characters/upload/<session_id>/<character_type>/<character_name>", self.upload_character, ["POST"], "上传图片新增角色")
        register(f"/{PLUGIN_NAME}/config", self.get_config, ["GET"], "读取插件配置")

    async def list_characters(self):
        """
        列出角色记忆

        支持 session_id / character_type / keyword 过滤，keyword 在 Python 侧匹配

        Returns:
            {"characters": [...], "total": N}
        """
        try:
            session_id = request.query.get("session_id") or None
            character_type = request.query.get("character_type") or None
            keyword = (request.query.get("keyword") or "").strip().lower()

            if character_type and character_type not in VALID_CHARACTER_TYPES:
                return error_response("character_type 只能是 self 或 character", status_code=400)

            memories = await self.plugin.milvus_manager.query_all_memories(
                character_type=character_type,
                session_id=session_id,
                limit=MAX_QUERY_LIMIT
            )

            characters = []
            for memory in memories:
                text = memory.get("text") or ""
                character_name = memory.get("character_name") or ""
                if keyword and keyword not in character_name.lower() and keyword not in text.lower():
                    continue

                timestamp = memory.get("timestamp")
                try:
                    created_at = datetime.fromtimestamp(int(timestamp)).strftime("%Y-%m-%d %H:%M:%S")
                except (TypeError, ValueError, OSError, OverflowError):
                    created_at = ""

                characters.append({
                    "id": memory.get("id"),
                    "session_id": memory.get("session_id"),
                    "character_type": memory.get("character_type"),
                    "character_name": character_name,
                    "text": text,
                    "timestamp": timestamp,
                    "persona_id": memory.get("persona_id"),
                    "created_at": created_at
                })

            characters.sort(key=lambda item: item.get("timestamp") or 0, reverse=True)
            return json_response({"characters": characters, "total": len(characters)})
        except Exception as e:
            logger.error(f"[角色认知] 列出角色记忆失败: {e}")
            return error_response(str(e), status_code=500)

    async def list_sessions(self):
        """
        列出所有会话及其记录数量

        Returns:
            {"sessions": [{"session_id": ..., "count": N, "self_count": N, "character_count": N}]}
        """
        try:
            milvus = self.plugin.milvus_manager
            memories = await milvus.query_all_memories(limit=MAX_QUERY_LIMIT)

            counts = {}
            for memory in memories:
                session_id = memory.get("session_id") or ""
                if not session_id:
                    continue
                entry = counts.setdefault(session_id, {"count": 0, "self_count": 0, "character_count": 0})
                entry["count"] += 1
                if memory.get("character_type") == "self":
                    entry["self_count"] += 1
                elif memory.get("character_type") == "character":
                    entry["character_count"] += 1

            sessions = [
                {
                    "session_id": session_id,
                    "count": counts[session_id]["count"],
                    "self_count": counts[session_id]["self_count"],
                    "character_count": counts[session_id]["character_count"]
                }
                for session_id in milvus.distinct_sessions(memories)
            ]
            return json_response({"sessions": sessions})
        except Exception as e:
            logger.error(f"[角色认知] 列出会话失败: {e}")
            return error_response(str(e), status_code=500)

    async def get_stats(self):
        """
        统计角色记忆整体情况

        Returns:
            记录总数、自身/角色数量、会话数、角色名列表与 Milvus 状态
        """
        try:
            milvus = self.plugin.milvus_manager
            memories = await milvus.query_all_memories(limit=MAX_QUERY_LIMIT)

            self_count = 0
            character_count = 0
            character_names = set()
            for memory in memories:
                if memory.get("character_type") == "self":
                    self_count += 1
                elif memory.get("character_type") == "character":
                    character_count += 1
                    character_name = memory.get("character_name")
                    if character_name:
                        character_names.add(character_name)

            return json_response({
                "total": len(memories),
                "self_count": self_count,
                "character_count": character_count,
                "session_count": len(milvus.distinct_sessions(memories)),
                "character_names": sorted(character_names),
                "milvus_connected": milvus.is_connected(),
                "milvus_error": milvus.get_error()
            })
        except Exception as e:
            logger.error(f"[角色认知] 统计角色记忆失败: {e}")
            return error_response(str(e), status_code=500)

    async def delete_characters(self):
        """
        批量删除角色记忆

        请求体: {"ids": [1, 2, 3]}

        Returns:
            {"deleted": N}
        """
        try:
            payload = await request.json(default={})
            if not isinstance(payload, dict):
                return error_response("请求体必须是 JSON 对象", status_code=400)

            ids = payload.get("ids")
            if not isinstance(ids, list) or not ids:
                return error_response("ids 必须是非空数组", status_code=400)

            normalized_ids = []
            for raw_id in ids:
                try:
                    normalized_ids.append(int(raw_id))
                except (TypeError, ValueError):
                    return error_response(f"无效的记忆 ID: {raw_id}", status_code=400)

            deleted = await self.plugin.milvus_manager.delete_memories(normalized_ids)
            if deleted <= 0:
                return error_response("删除失败，请检查 Milvus 连接状态", status_code=500)

            logger.info(f"[角色认知] 管理面板删除角色记忆: {normalized_ids}")
            return json_response({"deleted": deleted})
        except Exception as e:
            logger.error(f"[角色认知] 删除角色记忆失败: {e}")
            return error_response(str(e), status_code=500)

    async def rename_character(self):
        """
        重命名角色记忆

        请求体: {"id": 1, "character_name": "新名字"}

        Returns:
            {"updated": true}
        """
        try:
            payload = await request.json(default={})
            if not isinstance(payload, dict):
                return error_response("请求体必须是 JSON 对象", status_code=400)

            try:
                memory_id = int(payload.get("id"))
            except (TypeError, ValueError):
                return error_response("id 必须是整数", status_code=400)

            raw_name = payload.get("character_name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                return error_response("角色名不能为空", status_code=400)
            character_name = raw_name.strip()

            memory = await self.plugin.milvus_manager.get_memory_by_id(memory_id)
            if not memory:
                return error_response("记录不存在", status_code=404)
            if memory.get("character_type") == "self":
                return error_response("自身形象记录不支持重命名（自身形象的角色名必须为空）", status_code=400)

            updated = await self.plugin.milvus_manager.replace_memory(
                memory_id,
                character_name=character_name
            )
            if not updated:
                return error_response("重命名失败，请检查向量模型与 Milvus 连接", status_code=500)

            logger.info(f"[角色认知] 管理面板重命名角色: {memory_id} -> {character_name}")
            return json_response({"updated": True})
        except Exception as e:
            logger.error(f"[角色认知] 重命名角色失败: {e}")
            return error_response(str(e), status_code=500)

    async def update_character(self):
        """
        更新角色记忆（特征描述 / 角色名 / 角色类型均可选）

        请求体: {"id": 1, "text": "...", "character_name": "...", "character_type": "..."}

        Returns:
            {"updated": true}
        """
        try:
            payload = await request.json(default={})
            if not isinstance(payload, dict):
                return error_response("请求体必须是 JSON 对象", status_code=400)

            try:
                memory_id = int(payload.get("id"))
            except (TypeError, ValueError):
                return error_response("id 必须是整数", status_code=400)

            memory = await self.plugin.milvus_manager.get_memory_by_id(memory_id)
            if not memory:
                return error_response("记录不存在", status_code=404)

            fields = {}
            if payload.get("text") is not None:
                text = payload.get("text")
                if not isinstance(text, str) or not text.strip():
                    return error_response("特征描述不能为空", status_code=400)
                fields["text"] = text.strip()

            if payload.get("character_name") is not None:
                character_name = payload.get("character_name")
                if not isinstance(character_name, str):
                    return error_response("角色名必须是字符串", status_code=400)
                fields["character_name"] = character_name.strip()

            if payload.get("character_type") is not None:
                character_type = payload.get("character_type")
                if character_type not in VALID_CHARACTER_TYPES:
                    return error_response("character_type 只能是 self 或 character", status_code=400)
                fields["character_type"] = character_type

            # 校验合并后的最终状态，避免出现「自身形象带角色名」等非法组合
            final_type = fields.get("character_type", memory.get("character_type") or "")
            final_name = fields.get("character_name", memory.get("character_name") or "")
            if final_type == "self" and final_name:
                return error_response("自身形象的角色名必须为空", status_code=400)
            if final_type == "character" and not final_name:
                return error_response("角色类型为 character 时角色名不能为空", status_code=400)

            updated = await self.plugin.milvus_manager.replace_memory(memory_id, **fields)
            if not updated:
                return error_response("更新失败，请检查向量模型与 Milvus 连接", status_code=500)

            logger.info(f"[角色认知] 管理面板更新角色记忆: {memory_id}, 字段: {list(fields.keys())}")
            return json_response({"updated": True})
        except Exception as e:
            logger.error(f"[角色认知] 更新角色记忆失败: {e}")
            return error_response(str(e), status_code=500)

    async def add_character(self):
        """
        手动新增角色记忆

        请求体: {"session_id": "...", "character_name": "...", "character_type": "self|character", "text": "..."}

        Returns:
            {"added": true}
        """
        try:
            payload = await request.json(default={})
            if not isinstance(payload, dict):
                return error_response("请求体必须是 JSON 对象", status_code=400)

            session_id = payload.get("session_id")
            if not isinstance(session_id, str) or not session_id.strip():
                return error_response("session_id 不能为空", status_code=400)

            character_type = payload.get("character_type")
            if character_type not in VALID_CHARACTER_TYPES:
                return error_response("character_type 只能是 self 或 character", status_code=400)

            raw_name = payload.get("character_name")
            if raw_name is not None and not isinstance(raw_name, str):
                return error_response("角色名必须是字符串", status_code=400)
            character_name = (raw_name or "").strip()
            if character_type == "self":
                character_name = ""
            elif not character_name:
                return error_response("角色类型为 character 时角色名不能为空", status_code=400)

            text = payload.get("text")
            if not isinstance(text, str) or len(text.strip()) < MIN_TEXT_LENGTH:
                return error_response(f"特征描述不能为空且至少 {MIN_TEXT_LENGTH} 个字符", status_code=400)

            added = await self.plugin.milvus_manager.add_memory(
                text=text.strip(),
                session_id=session_id.strip(),
                character_type=character_type,
                character_name=character_name
            )
            if not added:
                return error_response("新增失败，请检查向量模型与 Milvus 连接", status_code=500)

            logger.info(f"[角色认知] 管理面板新增角色记忆: {session_id}, 类型: {character_type}, 名称: {character_name}")
            return json_response({"added": True})
        except Exception as e:
            logger.error(f"[角色认知] 新增角色记忆失败: {e}")
            return error_response(str(e), status_code=500)

    async def upload_character(self, session_id=None, character_type=None, character_name=None):
        """
        上传图片并自动分析特征后写入记忆

        Args:
            session_id: 会话ID（路径参数，缺省时读取 query）
            character_type: 角色类型（路径参数，缺省时读取 query）
            character_name: 角色名称（路径参数，缺省时读取 query）

        query 参数: session_id / character_name / character_type / replace_id(可选)
        表单字段: file

        Returns:
            {"added": true, "character_name": ..., "text": ...}
        """
        temp_path = None
        try:
            # 路径参数优先，兼容 bridge 不支持 query 的限制；直接调用时可使用 query 参数
            session_id = (session_id or request.query.get("session_id") or "").strip()
            if not session_id:
                return error_response("session_id 不能为空", status_code=400)

            character_type = character_type or request.query.get("character_type")
            if character_type not in VALID_CHARACTER_TYPES:
                return error_response("character_type 只能是 self 或 character", status_code=400)

            character_name = (character_name or request.query.get("character_name") or "").strip()
            if character_type == "self":
                character_name = ""
            elif not character_name:
                return error_response("角色类型为 character 时角色名不能为空", status_code=400)

            replace_id = None
            raw_replace_id = request.query.get("replace_id")
            if raw_replace_id:
                try:
                    replace_id = int(raw_replace_id)
                except (TypeError, ValueError):
                    return error_response("replace_id 必须是整数", status_code=400)

            files = await request.files()
            upload = files.get("file")
            if not isinstance(upload, PluginUploadFile):
                return error_response("missing file", status_code=400)

            ext = Path(upload.filename or "").suffix.lower() or ".jpg"
            if ext not in ALLOWED_IMAGE_EXTS:
                return error_response("不支持的图片格式，请上传 jpg/jpeg/png/webp/gif/bmp 图片", status_code=400)

            temp_dir = getattr(self.plugin.image_processor, "temp_dir", None) or Path(tempfile.gettempdir())
            temp_dir = Path(temp_dir)
            temp_dir.mkdir(parents=True, exist_ok=True)

            temp_path = temp_dir / f"web_upload_{int(time.time())}_{uuid4().hex[:8]}{ext}"
            await upload.save(temp_path)

            with open(temp_path, "rb") as f:
                image_bytes = f.read()
            if not image_bytes:
                return error_response("上传的图片内容为空", status_code=400)

            img_base64 = self.plugin.image_processor.image_bytes_to_base64(image_bytes, ext)
            # 主模型支持多模态时由主模型识图，否则使用配置的视觉模型
            provider_id = await self.plugin.image_processor.resolve_vision_provider(session_id)
            feature_desc = await self.plugin.image_processor.analyze_image_for_recognition(
                img_base64,
                character_name=character_name,
                provider_id=provider_id
            )
            if not feature_desc:
                return error_response("图片分析失败，请检查视觉模型配置", status_code=502)
            if feature_indicates_no_person(feature_desc):
                return error_response("图片中没有检测到人物形象，请更换图片", status_code=422)

            milvus = self.plugin.milvus_manager
            if replace_id is not None:
                updated = await milvus.replace_memory(
                    replace_id,
                    text=feature_desc,
                    character_name=character_name,
                    character_type=character_type,
                    session_id=session_id
                )
                if not updated:
                    return error_response("替换记录失败，请确认该记录是否存在", status_code=500)
            else:
                added = await milvus.add_memory(
                    text=feature_desc,
                    session_id=session_id,
                    character_type=character_type,
                    character_name=character_name
                )
                if not added:
                    return error_response("写入记忆失败，请检查向量模型与 Milvus 连接", status_code=500)

            logger.info(f"[角色认知] 管理面板上传图片新增记忆: {session_id}, 类型: {character_type}, 名称: {character_name}")
            return json_response({
                "added": True,
                "character_name": character_name,
                "text": feature_desc
            })
        except Exception as e:
            logger.error(f"[角色认知] 上传图片新增角色失败: {e}")
            return error_response(str(e), status_code=500)
        finally:
            if temp_path is not None:
                self.plugin.image_processor.cleanup_temp_file(temp_path)

    async def get_config(self):
        """
        读取插件当前配置（只读）

        Returns:
            配置项与 Milvus 连接状态
        """
        try:
            config = self.plugin.config or {}
            milvus = self.plugin.milvus_manager
            return json_response({
                "vision_provider_id": config.get("vision_provider_id") or getattr(self.plugin, "vision_provider_id", "") or "",
                "similarity_threshold": config.get("similarity_threshold", getattr(self.plugin, "similarity_threshold", 0.65)),
                "hair_color_threshold": config.get("hair_color_threshold", getattr(self.plugin, "hair_color_threshold", 0.8)),
                "eye_white_threshold": config.get("eye_white_threshold", getattr(self.plugin, "eye_white_threshold", 0.8)),
                "eye_pupil_threshold": config.get("eye_pupil_threshold", getattr(self.plugin, "eye_pupil_threshold", 0.8)),
                "racial_feature_threshold": config.get("racial_feature_threshold", getattr(self.plugin, "racial_feature_threshold", 0.8)),
                "collection_name": getattr(milvus, "collection_name", ""),
                "milvus_host": getattr(milvus, "milvus_host", ""),
                "milvus_port": getattr(milvus, "milvus_port", 0),
                "embedding_model": getattr(milvus, "custom_embedding_model", ""),
                "embedding_dim": getattr(milvus, "custom_embedding_dim", 0),
                "milvus_connected": milvus.is_connected(),
                "prefer_main_model_vision": config.get("prefer_main_model_vision", True),
                "reinforce_on_match": config.get("reinforce_on_match", True),
                "reinforce_min_score": config.get("reinforce_min_score", 0.92),
                "dedupe_similarity_threshold": config.get("dedupe_similarity_threshold", 0.97),
                "max_prototypes_per_character": config.get("max_prototypes_per_character", 12)
            })
        except Exception as e:
            logger.error(f"[角色认知] 读取插件配置失败: {e}")
            return error_response(str(e), status_code=500)
