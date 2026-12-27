"""
Milvus 数据库管理模块
负责 Milvus 连接、向量存储和检索
"""
import asyncio
import json
import aiohttp
from typing import List, Dict, Optional
from pathlib import Path

from astrbot.api import logger

# Milvus 相关
from pymilvus import (
    connections, Collection, CollectionSchema, FieldSchema, DataType,
    utility, MilvusException
)


class MilvusManager:
    """Milvus 数据库管理器"""
    
    def __init__(self, config: dict):
        """
        初始化 Milvus 管理器（仅保存配置，不做网络连接，避免阻塞事件循环）

        Args:
            config: 插件配置字典
        """
        # Milvus 配置
        self.milvus_host = config.get("milvus_host", "localhost")
        self.milvus_port = config.get("milvus_port", 19530)
        self.milvus_db_name = config.get("milvus_db_name", "default")
        self.milvus_token = config.get("milvus_token", "")
        self.milvus_user = config.get("milvus_user", "")
        self.milvus_password = config.get("milvus_password", "")
        self.collection_name = config.get("collection_name", "self_recognition_memory")

        # 向量模型配置
        self.custom_embedding_api_key = config.get("embedding_api_key", "")
        self.custom_embedding_api_base = config.get("embedding_api_base", "")
        self.custom_embedding_model = config.get("embedding_model", "text-embedding-v4")
        self.custom_embedding_dim = config.get("embedding_dim", 1024)

        # 判断是否使用自定义向量模型
        self.use_custom_embedding = bool(self.custom_embedding_api_key)

        # Milvus 连接状态（初始化连接在 async initialize() 中进行）
        self._milvus_connected = False
        self._milvus_error = None
        self.collection = None
        self._collection_loaded = False
        self._connect_lock = None
    
    def _try_connect_milvus(self):
        """尝试连接 Milvus（同步，须在线程池中执行），失败不阻止插件运行"""
        try:
            self._connect_milvus()
            self._init_collection()
            self._milvus_connected = True
            self._milvus_error = None
        except Exception as e:
            self._milvus_connected = False
            self._milvus_error = str(e)
            logger.warning(f"[角色认知] Milvus 连接初始化失败，插件将加载但功能受限: {e}")
            logger.warning("[角色认知] 请检查 Milvus 配置和认证信息，修复后重启 AstrBot")
    
    def _get_connect_lock(self) -> asyncio.Lock:
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        return self._connect_lock

    async def initialize(self) -> None:
        """在异步生命周期中初始化 Milvus 连接（网络操作放入线程池）"""
        async with self._get_connect_lock():
            if self._milvus_connected:
                return
            await asyncio.to_thread(self._try_connect_milvus)

    async def _ensure_milvus_connected_async(self) -> bool:
        """确保 Milvus 已连接（异步封装，重连在线程池执行）"""
        if self._milvus_connected and self.collection is not None:
            return True
        async with self._get_connect_lock():
            if self._milvus_connected and self.collection is not None:
                return True
            return await asyncio.to_thread(self._ensure_milvus_connected_sync)

    def _ensure_milvus_connected_sync(self) -> bool:
        """确保 Milvus 已连接（同步，须在线程池中执行）"""
        if self._milvus_connected and self.collection is not None:
            return True

        try:
            self._connect_milvus()
            self._init_collection()
            self._milvus_connected = True
            self._milvus_error = None
            return True
        except Exception as e:
            self._milvus_error = str(e)
            logger.error(f"[角色认知] Milvus 连接失败: {e}")
            return False
    
    def _connect_milvus(self):
        """连接到 Milvus 数据库"""
        # 构建连接参数，支持多种认证方式
        connect_params = {
            "alias": "default",
            "host": self.milvus_host,
            "port": self.milvus_port,
            "db_name": self.milvus_db_name
        }
        
        # 优先使用 token（适用于 Zilliz Cloud 等）
        if self.milvus_token:
            connect_params["token"] = self.milvus_token
            logger.info("[角色认知] 使用 Token 认证连接 Milvus")
        # 否则使用用户名密码认证
        elif self.milvus_user and self.milvus_password:
            connect_params["user"] = self.milvus_user
            connect_params["password"] = self.milvus_password
            logger.info(f"[角色认知] 使用用户名密码认证连接 Milvus: {self.milvus_user}")
        # 无认证配置时，尝试使用 Milvus 默认认证（root/Milvus）
        else:
            # Milvus 开启认证后的默认用户名密码
            connect_params["user"] = "root"
            connect_params["password"] = "Milvus"
            logger.info("[角色认知] 未配置认证信息，尝试使用默认认证 (root/Milvus)")
        
        connections.connect(**connect_params)
        logger.info(f"[角色认知] 已连接 Milvus: {self.milvus_host}:{self.milvus_port}, 数据库: {self.milvus_db_name}")
    
    def _get_embedding_dim_from_config(self) -> int:
        """获取配置的向量维度"""
        if self.custom_embedding_dim:
            return self.custom_embedding_dim
        return 1024
    
    def _init_collection(self):
        """初始化 Milvus 集合"""
        self._collection_loaded = False
        embedding_dim = self._get_embedding_dim_from_config()
        
        if utility.has_collection(self.collection_name, using="default"):
            self.collection = Collection(self.collection_name, using="default")
            # 验证现有集合的维度是否匹配配置
            schema = self.collection.schema
            for field in schema.fields:
                if field.name == "embedding":
                    existing_dim = field.params.get("dim")
                    if existing_dim != embedding_dim:
                        logger.warning(f"[角色认知] 集合维度不匹配！配置维度: {embedding_dim}, 集合维度: {existing_dim}")
                        logger.warning("[角色认知] 这可能导致向量搜索失败，请确保配置的 embedding_dim 与集合维度一致")
                    break
            logger.info(f"[角色认知] 集合 {self.collection_name} 已存在，维度: {embedding_dim}")
            return
        
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embedding_dim),
            FieldSchema(name="session_id", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="persona_id", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="character_type", dtype=DataType.VARCHAR, max_length=50),  # 新增: 区分是自己还是角色
            FieldSchema(name="character_name", dtype=DataType.VARCHAR, max_length=255),  # 新增: 角色名称
            FieldSchema(name="timestamp", dtype=DataType.INT64)
        ]
        schema = CollectionSchema(fields, description="角色认知记忆集合")
        self.collection = Collection(self.collection_name, schema, using="default")
        
        index_params = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        self.collection.create_index(field_name="embedding", index_params=index_params)
        logger.info(f"[角色认知] 集合 {self.collection_name} 创建成功，维度: {embedding_dim}")
    
    async def get_embedding(self, text: str) -> List[float]:
        """获取文本的向量表示"""
        if not text or not text.strip():
            raise ValueError("嵌入查询文本不能为空")
        if not self.use_custom_embedding:
            raise ValueError("请配置自定义向量模型 API Key")
        return await self._get_embedding_custom(text)
    
    async def _get_embedding_custom(self, text: str) -> List[float]:
        """使用自定义向量模型获取向量"""
        if not self.custom_embedding_api_key:
            raise ValueError("自定义向量模型未配置 API Key")
        
        # 支持多种 API 格式
        if self.custom_embedding_api_base:
            base_url = self.custom_embedding_api_base.rstrip('/')
        else:
            # 阿里云 DashScope OpenAI 兼容模式
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        
        # 检查 base_url 是否已包含 /v1 或其他路径
        if base_url.endswith('/embeddings'):
            url = base_url
        elif base_url.endswith('/v1'):
            url = f"{base_url}/embeddings"
        else:
            url = f"{base_url}/v1/embeddings"
        
        headers = {
            "Authorization": f"Bearer {self.custom_embedding_api_key}",
            "Content-Type": "application/json"
        }
        
        # 构建请求体
        payload = {
            "model": self.custom_embedding_model,
            "input": text
        }
        # 只有 OpenAI 兼容 API 支持 dimensions 参数
        if self.custom_embedding_dim and "openai" not in url.lower():
            pass
        elif self.custom_embedding_dim:
            payload["dimensions"] = self.custom_embedding_dim
        
        logger.debug(f"[角色认知] Embedding API 请求: {url}")
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, headers=headers, timeout=30) as resp:
                    if resp.status != 200:
                        error_text = await resp.text()
                        logger.error(f"[角色认知] Embedding API 错误响应: {error_text}")
                        raise Exception(f"HTTP {resp.status}: {error_text}")
                    result = await resp.json()
                    
                    if "data" not in result or len(result["data"]) == 0:
                        raise Exception(f"API 返回格式异常: {result}")
                    
                    embedding = result["data"][0]["embedding"]
                    logger.info(f"[角色认知] Embedding 成功，维度: {len(embedding)}")
                    return embedding
        except aiohttp.ClientError as e:
            logger.error(f"[角色认知] 网络请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"[角色认知] 自定义 Embedding 调用失败: {e}")
            raise
    
    async def add_memory(
        self,
        text: str,
        session_id: str,
        character_type: str = "self",
        character_name: str = "",
        persona_id: str = ""
    ) -> bool:
        """
        添加记忆到 Milvus

        Args:
            text: 特征描述文本
            session_id: 会话ID
            character_type: 角色类型 ("self" 或 "character")
            character_name: 角色名称
            persona_id: 人设ID

        Returns:
            是否添加成功
        """
        try:
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法添加记忆")
                return False

            embedding = await self.get_embedding(text)
            import time
            data = [
                [text],
                [embedding],
                [session_id],
                [persona_id],
                [character_type],
                [character_name],
                [int(time.time())]
            ]
            await asyncio.to_thread(self._insert_records_sync, data, True)
            logger.info(f"[角色认知] 记忆添加成功: {text[:50]}...")
            return True
        except Exception as e:
            logger.error(f"[角色认知] 添加记忆失败: {e}")
            return False
    
    async def search_memory(
        self,
        query_text: str,
        session_id: str,
        character_type: str = None,
        top_k: int = 3
    ) -> List[Dict]:
        """
        搜索记忆

        Args:
            query_text: 查询文本
            session_id: 会话ID
            character_type: 角色类型过滤 (可选)
            top_k: 返回结果数量

        Returns:
            匹配的记忆列表
        """
        try:
            query_vec = await self.get_embedding(query_text)
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法检索记忆")
                return []
            return await asyncio.to_thread(
                self._search_sync, query_vec, session_id, character_type, top_k
            )
        except Exception as e:
            logger.error(f"[角色认知] 检索失败: {e}")
            return []
    
    async def query_memories(
        self,
        session_id: str,
        character_type: str = None,
        limit: int = 20
    ) -> List[Dict]:
        """
        直接查询记忆（不需要向量搜索，适用于列表查询等场景）

        Args:
            session_id: 会话ID
            character_type: 角色类型过滤 (可选)
            limit: 返回结果数量

        Returns:
            匹配的记忆列表
        """
        try:
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法查询记忆")
                return []
            return await asyncio.to_thread(
                self._query_sync, session_id, character_type, limit
            )
        except Exception as e:
            logger.error(f"[角色认知] 查询记忆失败: {e}")
            return []
    
    async def query_all_memories(
        self,
        character_type: str = None,
        session_id: str = None,
        limit: int = 500
    ) -> List[Dict]:
        """
        跨会话直接查询记忆（管理面板使用，不做向量搜索）

        Args:
            character_type: 角色类型过滤 (可选)
            session_id: 会话ID过滤 (可选)
            limit: 返回结果数量上限

        Returns:
            匹配的记忆列表（含主键 id）
        """
        try:
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法查询记忆")
                return []
            return await asyncio.to_thread(
                self._query_all_sync, character_type, session_id, limit
            )
        except Exception as e:
            logger.error(f"[角色认知] 查询全部记忆失败: {e}")
            return []
    
    async def get_memory_by_id(self, memory_id: int) -> Optional[Dict]:
        """
        按主键查询单条记忆

        Args:
            memory_id: 记忆主键 id

        Returns:
            记忆字典，不存在或出错时返回 None
        """
        try:
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法查询记忆")
                return None
            return await asyncio.to_thread(self._get_by_id_sync, memory_id)
        except Exception as e:
            logger.error(f"[角色认知] 按 ID 查询记忆失败: {e}")
            return None
    
    async def delete_memories(self, ids: List[int], flush: bool = True) -> int:
        """
        按主键批量删除记忆

        Args:
            ids: 待删除的记忆主键列表
            flush: 是否立即 flush；识别热路径上的原型替换可关闭（删除通过 tombstone 生效，无需 flush 即可检索到）

        Returns:
            提交删除的记录数量，出错或为空时返回 0
        """
        try:
            if not ids:
                logger.warning("[角色认知] 删除记忆时未提供有效 ID")
                return 0

            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法删除记忆")
                return 0

            normalized_ids = []
            for memory_id in ids:
                try:
                    normalized_ids.append(int(memory_id))
                except (TypeError, ValueError):
                    logger.warning(f"[角色认知] 忽略无效的记忆 ID: {memory_id}")

            if not normalized_ids:
                return 0

            deleted = await asyncio.to_thread(
                self._delete_sync, normalized_ids, flush
            )
            logger.info(f"[角色认知] 已删除 {len(normalized_ids)} 条记忆: {normalized_ids}")
            return deleted
        except Exception as e:
            logger.error(f"[角色认知] 删除记忆失败: {e}")
            return 0
    
    async def replace_memory(
        self,
        memory_id: int,
        text: str = None,
        character_name: str = None,
        character_type: str = None,
        session_id: str = None
    ) -> bool:
        """
        替换记忆内容（Milvus 不支持原地更新，采用删除后重新插入）

        Args:
            memory_id: 待更新的记忆主键 id
            text: 新的特征描述 (为 None 时保持原值)
            character_name: 新的角色名称 (为 None 时保持原值)
            character_type: 新的角色类型 (为 None 时保持原值)
            session_id: 新的会话ID (为 None 时保持原值)

        Returns:
            是否更新成功
        """
        try:
            old_memory = await self.get_memory_by_id(memory_id)
            if not old_memory:
                logger.error(f"[角色认知] 待更新的记忆不存在: {memory_id}")
                return False
            
            old_text = old_memory.get("text") or ""
            old_name = old_memory.get("character_name") or ""
            old_type = old_memory.get("character_type") or ""
            old_session = old_memory.get("session_id") or ""
            
            new_text = old_text if text is None else text
            new_name = old_name if character_name is None else character_name
            new_type = old_type if character_type is None else character_type
            new_session = old_session if session_id is None else session_id
            
            # 内容没有变化时不触碰数据库，避免无谓的向量重算
            if (new_text == old_text and new_name == old_name
                    and new_type == old_type and new_session == old_session):
                logger.info(f"[角色认知] 记忆内容无变化，跳过更新: {memory_id}")
                return True
            
            if await self.delete_memories([int(memory_id)]) <= 0:
                logger.error(f"[角色认知] 删除旧记忆失败，已取消更新: {memory_id}")
                return False
            
            return await self.add_memory(
                text=new_text,
                session_id=new_session,
                character_type=new_type,
                character_name=new_name,
                persona_id=old_memory.get("persona_id") or ""
            )
        except Exception as e:
            logger.error(f"[角色认知] 替换记忆失败: {e}")
            return False
    
    async def add_memory_with_embedding(
        self,
        text: str,
        embedding: List[float],
        session_id: str,
        character_type: str = "self",
        character_name: str = "",
        persona_id: str = "",
        flush: bool = True
    ) -> bool:
        """
        使用已有向量直接写入记忆（不再调用向量模型）

        Args:
            text: 特征描述文本
            embedding: 已计算好的向量
            session_id: 会话ID
            character_type: 角色类型 ("self" 或 "character")
            character_name: 角色名称
            persona_id: 人设ID
            flush: 是否立即 flush；强化写入位于识图热路径，可关闭（growing segment 依然可被检索）

        Returns:
            是否写入成功
        """
        try:
            if not text or not text.strip():
                logger.warning("[角色认知] 写入记忆的文本为空")
                return False
            if not embedding:
                logger.warning("[角色认知] 写入记忆的向量为空")
                return False
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法写入记忆")
                return False

            import time
            data = [
                [text],
                [embedding],
                [session_id],
                [persona_id],
                [character_type],
                [character_name],
                [int(time.time())]
            ]
            await asyncio.to_thread(self._insert_records_sync, data, flush)
            logger.info(f"[角色认知] 记忆添加成功（复用向量）: {text[:50]}...")
            return True
        except Exception as e:
            logger.error(f"[角色认知] 写入记忆失败: {e}")
            return False

    def _session_expr(self, session_id: str) -> str:
        """构建会话过滤表达式"""
        return f"session_id == {json.dumps(session_id, ensure_ascii=False)}"

    async def search_grouped(
        self,
        query_vec: List[float],
        session_id: str,
        max_groups: int = 8,
        group_size: int = 3
    ) -> List[Dict]:
        """
        按角色分组的向量检索

        同一个角色的多条原型只占一个候选名额，避免"某个角色的多条记录霸榜"，
        导致其他角色根本没有机会参与匹配。Milvus 不支持分组检索时自动退回普通检索 + Python 分组。

        Args:
            query_vec: 查询向量
            session_id: 会话ID
            max_groups: 最多返回多少个角色分组
            group_size: 每个分组最多返回多少条原型

        Returns:
            [{"character_type", "character_name", "best_score",
              "prototypes": [{"id", "text", "score", "timestamp", "persona_id"}]}]，按 best_score 降序
        """
        if not query_vec:
            return []

        try:
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法检索")
                return []
            return await asyncio.to_thread(
                self._search_grouped_sync, query_vec, session_id, max_groups, group_size
            )
        except Exception as e:
            logger.error(f"[角色认知] 分组检索失败: {e}")
            return []

    async def query_prototypes(
        self,
        session_id: str,
        character_type: str,
        character_name: str = "",
        with_embedding: bool = False,
        limit: int = 200
    ) -> List[Dict]:
        """
        查询某个角色（或"自己"）的全部原型记录

        Args:
            session_id: 会话ID
            character_type: 角色类型 ("self" 或 "character")
            character_name: 角色名称（self 传空字符串）
            with_embedding: 是否返回向量（用于去重 / 强化判断）
            limit: 返回数量上限

        Returns:
            原型列表（按时间升序）
        """
        try:
            if not await self._ensure_milvus_connected_async():
                logger.error("[角色认知] Milvus 未连接，无法查询原型")
                return []
            return await asyncio.to_thread(
                self._query_prototypes_sync,
                session_id,
                character_type,
                character_name,
                with_embedding,
                limit,
            )
        except Exception as e:
            logger.error(f"[角色认知] 查询角色原型失败: {e}")
            return []

    def distinct_sessions(self, memories: List[Dict]) -> List[str]:
        """
        从记忆列表中提取去重后的会话ID

        Args:
            memories: 记忆列表

        Returns:
            排序后的会话ID列表
        """
        sessions = set()
        for memory in memories or []:
            session_id = memory.get("session_id")
            if session_id:
                sessions.add(session_id)
        return sorted(sessions)
    
    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self._milvus_connected
    
    def get_error(self) -> Optional[str]:
        """获取连接错误信息"""
        return self._milvus_error
    
    def disconnect(self):
        """断开 Milvus 连接（同步）"""
        try:
            connections.disconnect("default")
            logger.info("[角色认知] Milvus 连接已断开")
        except Exception:
            pass
        finally:
            self._milvus_connected = False
            self._collection_loaded = False

    async def disconnect_async(self):
        """异步断开 Milvus 连接（网络操作放入线程池）"""
        await asyncio.to_thread(self.disconnect)
        self.collection = None

    def _load_collection_sync(self):
        """加载集合（同步，仅首次使用时执行一次）"""
        if not self._collection_loaded:
            self.collection.load()
            self._collection_loaded = True

    def _insert_records_sync(self, data: list, flush: bool):
        """写入记录（同步，须在线程池中执行）"""
        self.collection.insert(data)
        if flush:
            self.collection.flush()

    def _search_sync(self, query_vec: List[float], session_id: str, character_type: Optional[str], top_k: int) -> List[Dict]:
        """向量检索（同步，须在线程池中执行）"""
        self._load_collection_sync()
        search_params = {"metric_type": "IP", "params": {"nprobe": 10}}

        expr_parts = [f'session_id == "{session_id}"']
        if character_type:
            expr_parts.append(f'character_type == "{character_type}"')
        expr = " && ".join(expr_parts)

        results = self.collection.search(
            data=[query_vec],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["text", "session_id", "persona_id", "character_type", "character_name", "timestamp"]
        )

        memories = []
        if results:
            for hits in results:
                for hit in hits:
                    memories.append({
                        "text": hit.entity.get("text"),
                        "score": hit.score,
                        "session_id": hit.entity.get("session_id"),
                        "persona_id": hit.entity.get("persona_id"),
                        "character_type": hit.entity.get("character_type"),
                        "character_name": hit.entity.get("character_name"),
                        "timestamp": hit.entity.get("timestamp")
                    })
        return memories

    def _query_sync(self, session_id: str, character_type: Optional[str], limit: int) -> List[Dict]:
        """按会话直接查询（同步，须在线程池中执行）"""
        self._load_collection_sync()

        expr_parts = [f'session_id == "{session_id}"']
        if character_type:
            expr_parts.append(f'character_type == "{character_type}"')
        expr = " && ".join(expr_parts)

        results = self.collection.query(
            expr=expr,
            output_fields=["text", "session_id", "persona_id", "character_type", "character_name", "timestamp"],
            limit=limit
        )

        memories = []
        if results:
            for result in results:
                memories.append({
                    "text": result.get("text"),
                    "session_id": result.get("session_id"),
                    "persona_id": result.get("persona_id"),
                    "character_type": result.get("character_type"),
                    "character_name": result.get("character_name"),
                    "timestamp": result.get("timestamp")
                })
        return memories

    def _query_all_sync(self, character_type: Optional[str], session_id: Optional[str], limit: int) -> List[Dict]:
        """跨会话直接查询（同步，须在线程池中执行）"""
        self._load_collection_sync()

        expr_parts = []
        if session_id:
            expr_parts.append(f"session_id == {json.dumps(session_id, ensure_ascii=False)}")
        if character_type:
            expr_parts.append(f"character_type == {json.dumps(character_type, ensure_ascii=False)}")
        expr = " && ".join(expr_parts) if expr_parts else "id >= 0"

        results = self.collection.query(
            expr=expr,
            output_fields=["id", "text", "session_id", "persona_id", "character_type", "character_name", "timestamp"],
            limit=limit
        )

        memories = []
        if results:
            for result in results:
                memories.append({
                    "id": result.get("id"),
                    "text": result.get("text"),
                    "session_id": result.get("session_id"),
                    "persona_id": result.get("persona_id"),
                    "character_type": result.get("character_type"),
                    "character_name": result.get("character_name"),
                    "timestamp": result.get("timestamp")
                })
        return memories

    def _get_by_id_sync(self, memory_id: int) -> Optional[Dict]:
        """按主键查询单条（同步，须在线程池中执行）"""
        self._load_collection_sync()
        results = self.collection.query(
            expr=f"id == {int(memory_id)}",
            output_fields=["id", "text", "session_id", "persona_id", "character_type", "character_name", "timestamp"],
            limit=1
        )
        if not results:
            return None
        result = results[0]
        return {
            "id": result.get("id"),
            "text": result.get("text"),
            "session_id": result.get("session_id"),
            "persona_id": result.get("persona_id"),
            "character_type": result.get("character_type"),
            "character_name": result.get("character_name"),
            "timestamp": result.get("timestamp")
        }

    def _delete_sync(self, normalized_ids: List[int], flush: bool) -> int:
        """批量删除记录（同步，须在线程池中执行）"""
        expr = f"id in [{','.join(str(memory_id) for memory_id in normalized_ids)}]"
        self.collection.delete(expr)
        if flush:
            self.collection.flush()
        return len(normalized_ids)

    def _search_grouped_sync(
        self,
        query_vec: List[float],
        session_id: str,
        max_groups: int,
        group_size: int,
    ) -> List[Dict]:
        """分组检索（同步，须在线程池中执行）"""
        self._load_collection_sync()

        expr = self._session_expr(session_id)
        search_params = {"metric_type": "IP", "params": {"nprobe": 10}}
        output_fields = ["id", "text", "session_id", "persona_id", "character_type", "character_name", "timestamp"]

        try:
            results = self.collection.search(
                data=[query_vec],
                anns_field="embedding",
                param=search_params,
                limit=max_groups,
                expr=expr,
                output_fields=output_fields,
                group_by_field="character_name",
                group_size=group_size
            )
        except Exception as e:
            logger.warning(f"[角色认知] 分组检索不可用，退回普通检索: {e}")
            results = self.collection.search(
                data=[query_vec],
                anns_field="embedding",
                param=search_params,
                limit=max_groups * group_size,
                expr=expr,
                output_fields=output_fields
            )

        groups: Dict[tuple, Dict] = {}
        for hits in results or []:
            for hit in hits:
                entity = hit.entity
                ctype = entity.get("character_type") or ""
                cname = entity.get("character_name") or ""
                raw_score = getattr(hit, "score", None)
                if raw_score is None:
                    raw_score = hit.distance
                score = float(raw_score)

                key = (ctype, cname)
                group = groups.get(key)
                if group is None:
                    group = {
                        "character_type": ctype,
                        "character_name": cname,
                        "best_score": score,
                        "prototypes": []
                    }
                    groups[key] = group

                group["prototypes"].append({
                    "id": entity.get("id"),
                    "text": entity.get("text") or "",
                    "score": score,
                    "timestamp": entity.get("timestamp"),
                    "persona_id": entity.get("persona_id")
                })
                if score > group["best_score"]:
                    group["best_score"] = score

        ordered = sorted(groups.values(), key=lambda g: g["best_score"], reverse=True)[:max_groups]
        for group in ordered:
            group["prototypes"].sort(key=lambda p: p["score"], reverse=True)
        return ordered

    def _query_prototypes_sync(
        self,
        session_id: str,
        character_type: str,
        character_name: str,
        with_embedding: bool,
        limit: int,
    ) -> List[Dict]:
        """查询角色原型（同步，须在线程池中执行）"""
        self._load_collection_sync()

        expr = " && ".join([
            self._session_expr(session_id),
            f"character_type == {json.dumps(character_type, ensure_ascii=False)}",
            f"character_name == {json.dumps(character_name or '', ensure_ascii=False)}"
        ])
        fields = ["id", "text", "session_id", "persona_id", "character_type", "character_name", "timestamp"]
        if with_embedding:
            fields.append("embedding")

        results = self.collection.query(expr=expr, output_fields=fields, limit=limit)

        memories = []
        for result in results or []:
            item = {
                "id": result.get("id"),
                "text": result.get("text") or "",
                "session_id": result.get("session_id"),
                "persona_id": result.get("persona_id"),
                "character_type": result.get("character_type"),
                "character_name": result.get("character_name"),
                "timestamp": result.get("timestamp")
            }
            if with_embedding:
                item["embedding"] = result.get("embedding")
            memories.append(item)
        memories.sort(key=lambda m: m.get("timestamp") or 0)
        return memories
