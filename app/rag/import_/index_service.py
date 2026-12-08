from typing import Any

from app.infra.vectorstore.milvus_gateway import milvus_gateway
from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.logger import logger
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string

from pymilvus import DataType, MilvusClient



def validate_and_get_chunks(state: ImportGraphState) -> list[dict[str, Any]]:
    embedding_content: list[dict[str, Any]] = state.get("embeddings_content")
    if not embedding_content:
        logger.error(f"embedding_content内容为空，无法进行索引")
        raise ValueError(f"embedding_content内容为空，无法进行索引")
    return embedding_content


def prepared_chunks_collection():
    milvus_client: MilvusClient= milvus_gateway.client()
    has :bool = milvus_client.has_collection(collection_name = milvus_gateway.chunks_collection)
    if has:
        logger.info(f"切块集合{milvus_gateway.chunks_collection}已存在")
        milvus_client.load_collection(collection_name=milvus_gateway.chunks_collection)
        return
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )


    schema.add_field(field_name="chunk_id", datatype=DataType.INT64,  is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=600)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=600)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=600)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=600)
    schema.add_field(field_name="part", datatype=DataType.INT8)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
    field_name="dense_vector",
    index_type="HNSW",
    index_name = "dense_vector_index",
    metric_type="COSINE",
    params={"M": 64, "efConstruction": 100}
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        index_name="sparse_vector_index",
        metric_type="IP",
        params={"inverted_index_algo":"DAAT_MAXSCORE"}
    )

    milvus_client.create_collection(
        collection_name=milvus_gateway.chunks_collection,
        schema=schema,
        index_params=index_params
    )

    milvus_client.load_collection(collection_name=milvus_gateway.chunks_collection)



def insert_or_update_embeddings_content(embeddings_content: list[dict[str, Any]]):
    file_title = embeddings_content[0].get("file_title")
    milvus_client: MilvusClient = milvus_gateway.client()
    delete_result = milvus_client.delete(
        collection_name=milvus_gateway.chunks_collection,
        filter=f'file_title == "{escape_milvus_string(file_title)}"'
    )
    delete_count = delete_result.get("delete_count",0)
    logger.info(f"已删除{file_title}下 {delete_count} 条数据，准备插入新数据")
    insert_result = milvus_client.insert(
        collection_name=milvus_gateway.chunks_collection,
        data=embeddings_content
    )
    insert_count = insert_result.get("insert_count",0)
    logger.info(f"已插入{insert_count}条数据")
    ids:list = insert_result.get("ids",[])
    for id,chunk in zip(ids,embeddings_content):
        chunk["chunk_id"] = id


def index_chunks(state: ImportGraphState) -> ImportGraphState:
    """
    入库服务：
    1. 准备集合 schema 和索引
    2. 根据 item_name 删除旧数据
    3. 批量插入新的 chunks
    4. 回写 chunk_id 等入库结果
    """
    embeddings_content = validate_and_get_chunks(state)
    prepared_chunks_collection()
    insert_or_update_embeddings_content(embeddings_content)

    return state