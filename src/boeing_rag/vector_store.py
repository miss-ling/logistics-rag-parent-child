from __future__ import annotations

import json
import logging
import re
from threading import RLock
from typing import Any, Iterable

from pymilvus import DataType, MilvusClient
from rank_bm25 import BM25Okapi

from boeing_rag.config import Settings
from boeing_rag.orm import ChunkRecord, DocumentRecord
from boeing_rag.schemas import QueryFilters

# [新增] 中文 BM25 分词。
# 如果项目没有安装 jieba，会退化为英文单词 + 中文单字切分。
try:
    import jieba
except ImportError:  # pragma: no cover
    jieba = None


logger = logging.getLogger(__name__)


class VectorStore:
    """
    网购物流客服 RAG 混合检索存储。

    技术链路：

        Query Rewrite
            ↓
        BGE-M3 稠密向量
            ↓
        ┌─────────────────┬──────────────────┐
        │ Milvus 向量召回 │ BM25 关键词召回  │
        └─────────────────┴──────────────────┘
                          ↓
                      RRF 融合（作为候选列表）
                          ↓
                 原有 BGE-Reranker
                          ↓
                      答案生成

    职责说明：
    1. Milvus 保存文本块、稠密向量和物流业务元数据。
    2. BM25 在应用内构建关键词索引。
    3. 服务重启后，可以从 Milvus 中重新加载文本并重建 BM25。
    4. 本类只负责“召回 + RRF 融合”，不执行 rerank。
    5. search() 返回格式保持为 list[tuple[str, float]]，方便接入原有 rerank。
    """

    # [新增] 网购物流领域词，避免中文分词把固定业务词切碎。
    LOGISTICS_TERMS = (
        "包裹异常",
        "物流异常",
        "物流停滞",
        "物流理赔",
        "配送延迟",
        "派送失败",
        "拒收",
        "签收",
        "虚假签收",
        "已签收未收到",
        "丢件",
        "破损",
        "少件",
        "漏液",
        "退货",
        "换货",
        "退换货",
        "运费险",
        "逆向物流",
        "物流单号",
        "快递单号",
        "配送时效",
        "揽收",
        "在途",
        "末端配送",
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        # ------------------------------------------------------------------
        # [修改] 删除 QdrantClient，改为 MilvusClient。
        # ------------------------------------------------------------------
        milvus_uri = getattr(
            settings,
            "milvus_uri",
            "http://localhost:19530",
        )
        milvus_token = getattr(settings, "milvus_token", None)

        client_options: dict[str, Any] = {
            "uri": milvus_uri,
        }

        if milvus_token:
            client_options["token"] = milvus_token

        self.client = MilvusClient(**client_options)

        # [修改] 默认集合改成网购物流客服知识库。
        self.collection = getattr(
            settings,
            "milvus_collection",
            "logistics_customer_service",
        )

        self.dense_vector_name = getattr(
            settings,
            "dense_vector_name",
            "dense_vector",
        )

        # [新增] 每路召回候选数。
        # 应明显大于最终给大模型的上下文数，为 rerank 留出候选空间。
        self.hybrid_fetch_k = int(
            getattr(settings, "hybrid_fetch_k", 50)
        )

        # [新增] RRF 常数，一般使用 60。
        self.rrf_k = int(getattr(settings, "rrf_k", 60))

        # ------------------------------------------------------------------
        # [新增] BM25 内存索引。
        # ------------------------------------------------------------------
        self._bm25: BM25Okapi | None = None
        self._bm25_chunk_ids: list[str] = []

        # 结构：
        #
        # {
        #     "chunk-id": {
        #         "text": "包裹显示签收但未收到……",
        #         "payload": {
        #             "document_id": "...",
        #             "knowledge_type": "包裹异常",
        #             ...
        #         }
        #     }
        # }
        self._bm25_entries: dict[str, dict[str, Any]] = {}

        self._bm25_loaded = False
        self._bm25_dirty = True
        self._bm25_lock = RLock()

        self._register_logistics_terms()

    # ======================================================================
    # Milvus collection 管理
    # ======================================================================

    def ensure_collection(self, vector_size: int) -> None:
        """
        确保 Milvus collection 存在，并检查稠密向量维度。

        如果 collection 不存在，则创建。
        如果向量维度发生变化，则重新创建 collection。
        """

        if not self.client.has_collection(
            collection_name=self.collection
        ):
            self._create_collection(vector_size)
            return

        current_size = self._get_current_vector_size()

        if current_size is not None and current_size != vector_size:
            logger.warning(
                "Milvus collection %s 当前向量维度为 %s，"
                "但 embedding 模型输出维度为 %s，重新创建 collection。",
                self.collection,
                current_size,
                vector_size,
            )

            self.client.drop_collection(
                collection_name=self.collection
            )
            self._create_collection(vector_size)
            self._clear_bm25_index()
            return

        self.client.load_collection(
            collection_name=self.collection
        )

    def _get_current_vector_size(self) -> int | None:
        """获取 Milvus collection 中稠密向量字段的维度。"""

        description = self.client.describe_collection(
            collection_name=self.collection
        )

        for field in description.get("fields", []):
            if field.get("name") != self.dense_vector_name:
                continue

            params = field.get("params") or {}
            dimension = params.get("dim")

            if dimension is None:
                dimension = field.get("dim")

            if dimension is not None:
                return int(dimension)

        return None

    def _create_collection(self, vector_size: int) -> None:
        """
        [修改] 创建网购物流 RAG 使用的 Milvus collection。

        Milvus 保存：
        - 稠密向量；
        - 文本块；
        - 文档来源；
        - 包裹异常、理赔、退换货等业务元数据。
        """

        schema = MilvusClient.create_schema(
            auto_id=False,
            enable_dynamic_field=True,
        )

        # 主键
        schema.add_field(
            field_name="vector_id",
            datatype=DataType.VARCHAR,
            max_length=128,
            is_primary=True,
        )

        # BGE-M3 稠密向量
        schema.add_field(
            field_name=self.dense_vector_name,
            datatype=DataType.FLOAT_VECTOR,
            dim=vector_size,
        )

        # 文本块基础字段
        schema.add_field(
            field_name="chunk_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="raw_chunk_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="document_id",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="file_name",
            datatype=DataType.VARCHAR,
            max_length=512,
        )
        schema.add_field(
            field_name="text",
            datatype=DataType.VARCHAR,
            max_length=65535,
        )
        schema.add_field(
            field_name="content_type",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="page_start",
            datatype=DataType.INT64,
        )
        schema.add_field(
            field_name="page_end",
            datatype=DataType.INT64,
        )
        schema.add_field(
            field_name="citation_label",
            datatype=DataType.VARCHAR,
            max_length=2048,
        )
        schema.add_field(
            field_name="section_path",
            datatype=DataType.VARCHAR,
            max_length=4096,
        )

        # ------------------------------------------------------------------
        # [新增] 网购物流客服业务字段
        # ------------------------------------------------------------------

        # 示例：
        # 物流FAQ、包裹异常、物流理赔、退货规则、换货规则
        schema.add_field(
            field_name="knowledge_type",
            datatype=DataType.VARCHAR,
            max_length=128,
        )

        # 示例：
        # 丢件、破损、配送延迟、已签收未收到、派送失败
        schema.add_field(
            field_name="issue_type",
            datatype=DataType.VARCHAR,
            max_length=128,
        )

        # 示例：
        # 顺丰、中通、圆通、京东物流
        schema.add_field(
            field_name="carrier",
            datatype=DataType.VARCHAR,
            max_length=128,
        )

        # 示例：
        # 待揽收、运输中、派送中、已签收、退回中
        schema.add_field(
            field_name="order_status",
            datatype=DataType.VARCHAR,
            max_length=128,
        )

        # 示例：
        # 丢失理赔、破损理赔、运费险、七天无理由
        schema.add_field(
            field_name="policy_type",
            datatype=DataType.VARCHAR,
            max_length=128,
        )

        # ------------------------------------------------------------------
        # [兼容保留] 暂时保留原来的 report_type/report_year。
        # 避免 QueryFilters 和项目其他模块立即报错。
        # ------------------------------------------------------------------
        schema.add_field(
            field_name="report_type",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="report_year",
            datatype=DataType.INT64,
        )

        # 上下文化和表格质量元数据
        schema.add_field(
            field_name="table_quality_status",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="contextualization_model",
            datatype=DataType.VARCHAR,
            max_length=256,
        )
        schema.add_field(
            field_name="contextualization_prompt_version",
            datatype=DataType.VARCHAR,
            max_length=128,
        )

        # [新增] Milvus 稠密向量索引。
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name=self.dense_vector_name,
            index_name=f"{self.dense_vector_name}_index",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )

        self.client.create_collection(
            collection_name=self.collection,
            schema=schema,
            index_params=index_params,
            consistency_level="Strong",
        )

        self.client.load_collection(
            collection_name=self.collection
        )

    def delete_collection(self) -> None:
        """删除 Milvus collection 和本地 BM25 索引。"""

        if self.client.has_collection(
            collection_name=self.collection
        ):
            self.client.drop_collection(
                collection_name=self.collection
            )

        self._clear_bm25_index()

    def delete_document(self, document_id: str) -> None:
        """删除某个文档的所有文本块，并同步更新 BM25。"""

        if not self.client.has_collection(
            collection_name=self.collection
        ):
            return

        self.client.delete(
            collection_name=self.collection,
            filter=f"document_id == {self._quote(document_id)}",
        )

        # [新增] 同步删除 BM25 中属于该文档的文本块。
        with self._bm25_lock:
            stale_chunk_ids = [
                chunk_id
                for chunk_id, entry in self._bm25_entries.items()
                if entry.get("payload", {}).get("document_id")
                == document_id
            ]

            for chunk_id in stale_chunk_ids:
                self._bm25_entries.pop(chunk_id, None)

            self._bm25_dirty = True

    # ======================================================================
    # 文档写入
    # ======================================================================

    def upsert_chunks(
        self,
        chunks: list[ChunkRecord],
        documents_by_id: dict[str, DocumentRecord],
        dense_vectors: list[list[float]],
        sparse_vectors: list[Any] | None = None,
    ) -> None:
        """
        把文本块和 BGE-M3 稠密向量写入 Milvus。

        sparse_vectors 被保留只是为了兼容旧的 ingest 调用。
        新版 BM25 直接从文本构建，不再使用 Qdrant SparseVector。

        后续修改 ingest.py 后，可以删除 sparse_vectors 参数。
        """

        # [兼容保留]
        # 新版本不使用调用方传入的 Qdrant sparse_vectors。
        del sparse_vectors

        if len(chunks) != len(dense_vectors):
            raise ValueError(
                "chunks 和 dense_vectors 数量不一致："
                f"{len(chunks)} != {len(dense_vectors)}"
            )

        records: list[dict[str, Any]] = []

        for chunk, dense_vector in zip(
            chunks,
            dense_vectors,
            strict=True,
        ):
            document = documents_by_id[chunk.document_id]
            metadata = chunk.metadata_json or {}

            text = self._extract_chunk_text(chunk)

            if not chunk.vector_id:
                raise ValueError(
                    f"Chunk {chunk.id} 缺少 Milvus vector_id"
                )

            knowledge_type = (
                metadata.get("knowledge_type")
                or metadata.get("document_type")
                or document.report_type
                or "物流FAQ"
            )

            issue_type = metadata.get("issue_type") or ""
            carrier = metadata.get("carrier") or ""
            order_status = metadata.get("order_status") or ""
            policy_type = metadata.get("policy_type") or ""

            record: dict[str, Any] = {
                "vector_id": str(chunk.vector_id),
                self.dense_vector_name: dense_vector,
                "chunk_id": str(chunk.id),
                "raw_chunk_id": str(chunk.id),
                "document_id": str(document.id),
                "file_name": self._clip(document.file_name or "", 512),
                "text": self._clip(text, 65535),
                "content_type": self._clip(
                    chunk.content_type or "text",
                    128,
                ),
                "page_start": (
                    int(chunk.page_start)
                    if chunk.page_start is not None
                    else -1
                ),
                "page_end": (
                    int(chunk.page_end)
                    if chunk.page_end is not None
                    else -1
                ),
                "citation_label": self._clip(
                    chunk.citation_label or "",
                    2048,
                ),
                "section_path": self._clip(
                    self._serialize_value(chunk.section_path),
                    4096,
                ),

                # 网购物流业务元数据
                "knowledge_type": self._clip(
                    str(knowledge_type),
                    128,
                ),
                "issue_type": self._clip(
                    str(issue_type),
                    128,
                ),
                "carrier": self._clip(
                    str(carrier),
                    128,
                ),
                "order_status": self._clip(
                    str(order_status),
                    128,
                ),
                "policy_type": self._clip(
                    str(policy_type),
                    128,
                ),

                # 兼容旧字段
                "report_type": self._clip(
                    document.report_type or str(knowledge_type),
                    128,
                ),
                "report_year": (
                    int(document.report_year)
                    if document.report_year is not None
                    else -1
                ),

                "table_quality_status": self._clip(
                    str(
                        metadata.get("table_quality_status")
                        or ""
                    ),
                    128,
                ),
                "contextualization_model": self._clip(
                    str(
                        metadata.get("contextualization_model")
                        or ""
                    ),
                    256,
                ),
                "contextualization_prompt_version": self._clip(
                    str(
                        metadata.get(
                            "contextualization_prompt_version"
                        )
                        or ""
                    ),
                    128,
                ),
            }

            records.append(record)

            # [新增] 同步更新本地 BM25 语料。
            with self._bm25_lock:
                self._bm25_entries[str(chunk.id)] = {
                    "text": text,
                    "payload": self._payload_from_record(record),
                }
                self._bm25_loaded = True
                self._bm25_dirty = True

        # Milvus 分批写入。
        for start in range(0, len(records), 128):
            batch = records[start : start + 128]

            self.client.upsert(
                collection_name=self.collection,
                data=batch,
            )

    # ======================================================================
    # Milvus + BM25 + RRF 混合检索
    # ======================================================================

    def search(
        self,
        query_vector: list[float],
        query_text: str,
        filters: QueryFilters,
        limit: int,
    ) -> list[tuple[str, float]]:
        """
        执行纯 RAG 混合召回：

        1. Milvus 稠密向量检索；
        2. BM25 关键词检索；
        3. RRF 倒数排名融合；
        4. 返回候选给原有 rerank。

        参数：
        - query_vector：BGE-M3 生成的查询向量；
        - query_text：原始查询或 Query Rewrite 后的查询；
        - filters：元数据过滤条件；
        - limit：RRF 融合后返回给 reranker 的候选数量。

        返回：
            [
                ("chunk-id-1", rrf_score),
                ("chunk-id-2", rrf_score),
            ]
        """

        if limit <= 0:
            return []

        if not query_text or not query_text.strip():
            raise ValueError(
                "query_text 不能为空，BM25 检索必须使用查询文本"
            )

        if self.client.has_collection(
            collection_name=self.collection
        ):
            self.client.load_collection(
                collection_name=self.collection
            )

        # 每路先扩大召回，再交给 RRF 和 reranker。
        branch_limit = max(
            self.hybrid_fetch_k,
            limit * 4,
            limit,
        )

        # [新增] Milvus 稠密召回。
        dense_hits = self._dense_search(
            query_vector=query_vector,
            filters=filters,
            limit=branch_limit,
        )

        # [新增] BM25 关键词召回。
        bm25_hits = self._bm25_search(
            query_text=query_text,
            filters=filters,
            limit=branch_limit,
        )

        branches: list[list[tuple[str, float]]] = []

        if dense_hits:
            branches.append(dense_hits)

        if bm25_hits:
            branches.append(bm25_hits)

        if not branches:
            return []

        # [新增] RRF 融合。
        fused_hits = self._rrf(
            branches=branches,
            k=self.rrf_k,
        )

        # [保留原有 rerank 链路]
        #
        # 这里不执行 rerank。
        # retrieval.py 拿到这些候选后，继续调用原来的 reranker。
        return fused_hits[:limit]

    def _dense_search(
        self,
        query_vector: list[float],
        filters: QueryFilters,
        limit: int,
    ) -> list[tuple[str, float]]:
        """使用 Milvus 执行 BGE-M3 稠密向量召回。"""

        if not self.client.has_collection(
            collection_name=self.collection
        ):
            return []

        filter_expression = self._build_filter(filters)

        result = self.client.search(
            collection_name=self.collection,
            data=[query_vector],
            anns_field=self.dense_vector_name,
            filter=filter_expression,
            limit=limit,
            output_fields=["chunk_id"],
            search_params={
                "metric_type": "COSINE",
                "params": {},
            },
        )

        if not result:
            return []

        hits: list[tuple[str, float]] = []

        for hit in result[0]:
            entity = hit.get("entity") or {}
            chunk_id = entity.get("chunk_id")

            # 兼容部分 pymilvus 版本的结果结构。
            if chunk_id is None:
                chunk_id = hit.get("chunk_id")

            if chunk_id is None:
                continue

            score = hit.get(
                "distance",
                hit.get("score", 0.0),
            )

            hits.append(
                (str(chunk_id), float(score))
            )

        return hits

    def _bm25_search(
        self,
        query_text: str,
        filters: QueryFilters,
        limit: int,
    ) -> list[tuple[str, float]]:
        """使用 BM25 执行关键词稀疏召回。"""

        self._ensure_bm25_index()

        with self._bm25_lock:
            if self._bm25 is None:
                return []

            if not self._bm25_chunk_ids:
                return []

            query_tokens = self._tokenize(query_text)

            if not query_tokens:
                return []

            scores = self._bm25.get_scores(query_tokens)

            ranked_indexes = sorted(
                range(len(scores)),
                key=lambda index: float(scores[index]),
                reverse=True,
            )

            hits: list[tuple[str, float]] = []

            for index in ranked_indexes:
                score = float(scores[index])

                # 没有关键词匹配的文本不进入 RRF。
                if score <= 0:
                    continue

                chunk_id = self._bm25_chunk_ids[index]
                entry = self._bm25_entries.get(chunk_id)

                if entry is None:
                    continue

                payload = entry.get("payload") or {}

                # BM25 也必须应用和 Milvus 相同的过滤条件。
                if not self._matches_filters(payload, filters):
                    continue

                hits.append((chunk_id, score))

                if len(hits) >= limit:
                    break

            return hits

    def _rrf(
        self,
        branches: list[list[tuple[str, float]]],
        k: int = 60,
    ) -> list[tuple[str, float]]:
        """
        Reciprocal Rank Fusion，倒数排名融合。

        RRF 不直接比较 Milvus cosine 分数和 BM25 分数，因为两种分数
        不在同一个数值空间。

        公式：

            RRF(document) = Σ 1 / (k + rank)

        一个文本块同时在 Milvus 和 BM25 中排名靠前时，其融合分数更高。
        """

        scores: dict[str, float] = {}

        for hits in branches:
            # 避免某个检索分支中的重复 ID 被重复计分。
            seen_in_branch: set[str] = set()

            for rank, (chunk_id, _source_score) in enumerate(
                hits,
                start=1,
            ):
                if chunk_id in seen_in_branch:
                    continue

                seen_in_branch.add(chunk_id)

                scores[chunk_id] = (
                    scores.get(chunk_id, 0.0)
                    + 1.0 / (k + rank)
                )

        return sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

    def rrf(
        self,
        branches: list[list[tuple[str, float]]],
        k: int | None = None,
    ) -> list[tuple[str, float]]:
        return self._rrf(
            branches=branches,
            k=self.rrf_k if k is None else k,
        )

    # ======================================================================
    # BM25 索引管理
    # ======================================================================

    def _ensure_bm25_index(self) -> None:
        """
        确保 BM25 索引已经初始化。

        第一次检索时：
        - 如果是刚启动的服务，从 Milvus 恢复文本；
        - 使用文本重新构建 BM25。

        文档新增或删除后：
        - 标记索引为 dirty；
        - 下一次检索时延迟重建。
        """

        with self._bm25_lock:
            if not self._bm25_loaded:
                self._load_bm25_entries_from_milvus()

            if not self._bm25_dirty:
                return

            if not self._bm25_entries:
                self._bm25 = None
                self._bm25_chunk_ids = []
                self._bm25_dirty = False
                return

            # 固定排序，使服务重启后的结果更加稳定。
            self._bm25_chunk_ids = sorted(
                self._bm25_entries.keys()
            )

            tokenized_corpus = [
                self._tokenize(
                    self._bm25_entries[chunk_id]["text"]
                )
                for chunk_id in self._bm25_chunk_ids
            ]

            self._bm25 = BM25Okapi(tokenized_corpus)
            self._bm25_dirty = False

    def _load_bm25_entries_from_milvus(self) -> None:
        """服务启动后，从 Milvus 恢复全部文本并准备重建 BM25。"""

        self._bm25_entries.clear()
        self._bm25_loaded = True
        self._bm25_dirty = True

        if not self.client.has_collection(
            collection_name=self.collection
        ):
            return

        output_fields = [
            "chunk_id",
            "document_id",
            "file_name",
            "content_type",
            "page_start",
            "page_end",
            "knowledge_type",
            "issue_type",
            "carrier",
            "order_status",
            "policy_type",
            "report_type",
            "report_year",
            "text",
        ]

        for rows in self._iterate_milvus_rows(output_fields):
            for row in rows:
                chunk_id = row.get("chunk_id")
                text = row.get("text")

                if not chunk_id or not text:
                    continue

                self._bm25_entries[str(chunk_id)] = {
                    "text": str(text),
                    "payload": {
                        key: value
                        for key, value in row.items()
                        if key != "text"
                    },
                }

    def _iterate_milvus_rows(
        self,
        output_fields: list[str],
    ) -> Iterable[list[dict[str, Any]]]:
        """
        分批读取 Milvus 中的文本。

        优先使用 query_iterator，兼容较新的 pymilvus。
        如果当前版本不支持，则使用 limit + offset。
        """

        if hasattr(self.client, "query_iterator"):
            iterator = self.client.query_iterator(
                collection_name=self.collection,
                batch_size=1000,
                filter='chunk_id != ""',
                output_fields=output_fields,
            )

            try:
                while True:
                    rows = iterator.next()

                    if not rows:
                        break

                    yield rows
            finally:
                iterator.close()

            return

        # 兼容旧 pymilvus。
        offset = 0
        batch_size = 1000

        while True:
            rows = self.client.query(
                collection_name=self.collection,
                filter='chunk_id != ""',
                output_fields=output_fields,
                limit=batch_size,
                offset=offset,
            )

            if not rows:
                break

            yield rows

            if len(rows) < batch_size:
                break

            offset += len(rows)

    def _clear_bm25_index(self) -> None:
        """清空进程内 BM25 索引。"""

        with self._bm25_lock:
            self._bm25 = None
            self._bm25_chunk_ids.clear()
            self._bm25_entries.clear()
            self._bm25_loaded = False
            self._bm25_dirty = True

    # ======================================================================
    # Milvus 与 BM25 的过滤条件
    # ======================================================================

    def _build_filter(
        self,
        filters: QueryFilters,
    ) -> str:
        """把 QueryFilters 转成 Milvus filter expression。"""

        expressions: list[str] = []

        # 原有通用过滤字段
        for field_name in (
            "document_id",
            "file_name",
            "report_type",
            "content_type",
        ):
            value = getattr(filters, field_name, None)

            if value is not None:
                expressions.append(
                    f"{field_name} == {self._quote(str(value))}"
                )

        report_year = getattr(filters, "report_year", None)
        report_year_min = getattr(
            filters,
            "report_year_min",
            None,
        )
        report_year_max = getattr(
            filters,
            "report_year_max",
            None,
        )

        if report_year is not None:
            expressions.append(
                f"report_year == {int(report_year)}"
            )

        if report_year_min is not None:
            expressions.append(
                f"report_year >= {int(report_year_min)}"
            )

        if report_year_max is not None:
            expressions.append(
                f"report_year <= {int(report_year_max)}"
            )

        # [新增] 网购物流业务过滤字段。
        # 即使当前 QueryFilters 尚未定义这些字段，getattr 也不会报错。
        for field_name in (
            "knowledge_type",
            "issue_type",
            "carrier",
            "order_status",
            "policy_type",
        ):
            value = getattr(filters, field_name, None)

            if value is not None:
                expressions.append(
                    f"{field_name} == {self._quote(str(value))}"
                )

        return " and ".join(expressions)

    def _matches_filters(
        self,
        payload: dict[str, Any],
        filters: QueryFilters,
    ) -> bool:
        """在 BM25 分支中应用与 Milvus 相同的元数据过滤。"""

        string_fields = (
            "document_id",
            "file_name",
            "report_type",
            "content_type",
            "knowledge_type",
            "issue_type",
            "carrier",
            "order_status",
            "policy_type",
        )

        for field_name in string_fields:
            expected = getattr(filters, field_name, None)

            if expected is None:
                continue

            actual = payload.get(field_name)

            if str(actual) != str(expected):
                return False

        report_year = getattr(filters, "report_year", None)
        report_year_min = getattr(
            filters,
            "report_year_min",
            None,
        )
        report_year_max = getattr(
            filters,
            "report_year_max",
            None,
        )

        actual_year = payload.get("report_year")

        if report_year is not None:
            if actual_year is None:
                return False

            if int(actual_year) != int(report_year):
                return False

        if report_year_min is not None:
            if actual_year is None:
                return False

            if int(actual_year) < int(report_year_min):
                return False

        if report_year_max is not None:
            if actual_year is None:
                return False

            if int(actual_year) > int(report_year_max):
                return False

        return True

    # ======================================================================
    # 文本处理
    # ======================================================================

    def _tokenize(self, text: str) -> list[str]:
        """
        中文 BM25 分词。

        示例：
            “包裹显示已签收但是没有收到怎么办”

        分词结果可能类似：
            ["包裹", "显示", "已签收", "没有", "收到"]
        """

        normalized = text.strip().lower()

        if not normalized:
            return []

        if jieba is not None:
            tokens = [
                token.strip()
                for token in jieba.lcut(normalized)
                if token.strip()
            ]
        else:
            # 未安装 jieba 时的降级策略。
            tokens = re.findall(
                r"[a-z0-9]+|[\u4e00-\u9fff]",
                normalized,
            )

        stopwords = {
            "的",
            "了",
            "呢",
            "吗",
            "啊",
            "呀",
            "哦",
            "我",
            "我们",
            "你",
            "你们",
            "请问",
            "一下",
            "如何",
            "怎么",
            "怎么办",
            "可以",
            "是否",
            "一个",
            "这个",
            "那个",
            "需要",
            "想要",
        }

        return [
            token
            for token in tokens
            if token
            and token not in stopwords
            and not token.isspace()
        ]

    def _register_logistics_terms(self) -> None:
        """向 jieba 注册网购物流领域词。"""

        if jieba is None:
            return

        for term in self.LOGISTICS_TERMS:
            jieba.add_word(term, freq=10000)

    @staticmethod
    def _extract_chunk_text(
        chunk: ChunkRecord,
    ) -> str:
        """
        从 ChunkRecord 中读取用于向量检索、BM25 和 rerank 的文本。

        优先使用上下文化后的文本。
        """

        field_names = (
            "contextualized_text",
            "contextual_text",
            "contextualized_content",
            "retrieval_text",
            "content",
            "text",
            "chunk_text",
            "raw_text",
        )

        for field_name in field_names:
            value = getattr(chunk, field_name, None)

            if isinstance(value, str) and value.strip():
                return value.strip()

        metadata = chunk.metadata_json or {}

        for field_name in field_names:
            value = metadata.get(field_name)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise ValueError(
            f"Chunk {chunk.id} 没有可用于 BM25 的文本。"
            "请检查 ChunkRecord 的 content/text/contextualized_text 字段。"
        )

    @staticmethod
    def _payload_from_record(
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """从 Milvus record 中提取 BM25 过滤使用的元数据。"""

        return {
            key: value
            for key, value in record.items()
            if key not in {
                "vector_id",
                "dense_vector",
                "text",
            }
            and not isinstance(value, list)
        }

    @staticmethod
    def _serialize_value(value: Any) -> str:
        if value is None:
            return ""

        if isinstance(value, str):
            return value

        return json.dumps(
            value,
            ensure_ascii=False,
        )

    @staticmethod
    def _quote(value: str) -> str:
        """把字符串安全转换成 Milvus 表达式字面量。"""

        return json.dumps(
            value,
            ensure_ascii=False,
        )

    @staticmethod
    def _clip(value: str, max_length: int) -> str:
        """防止文本超过 Milvus VARCHAR 最大长度。"""

        return value[:max_length]
