import json
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser

from pathlib import Path
from typing import Any
from app.infra.llm.providers import llm_provider
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import ITEM_NAME_CHUNKS_TOP_K
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger
from app.infra.vectorstore.milvus_gateway import milvus_gateway
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string
from pymilvus import DataType, MilvusClient
def validate_and_get_data(state: ImportGraphState) -> tuple[str, list[dict[str, Any]]]:
    file_title: str = state.get("file_title")
    chunks: list[dict[str, Any]] = state.get("chunks")
    md_path: str = state.get("md_path")

    if not chunks:
        if md_path and Path(md_path).is_file():
            json_file_obj: Path = Path(md_path).parent/"chunks.json"
            chunks = json.loads(json_file_obj.read_text(encoding="utf-8"))
        if not chunks:
            logger.error("chunks没有内容，备份数据也为空，请检查数据，业务终止")
            raise ValueError("chunks没有内容，备份数据也为空，请检查数据，业务终止")
        state["chunks"] = chunks
    if not file_title:
        file_title = "default_title"
    return file_title, chunks


def call_llm_to_recognize_item_name(chunks: list[dict[str, Any]], file_title: str) -> str:
    llm_client = llm_provider.chat(json_model=False)
    context: str = ""
    for chunk in chunks[:ITEM_NAME_CHUNKS_TOP_K]:
        context +=  f"父标题:{chunk.get('parent_title')},第{chunk.get('index')}个块，内容：{chunk.get('content')}\n"
    recognition_prompt = load_prompt("item_name_recognition",file_title = file_title, context = context)
    message = HumanMessage(content=recognition_prompt)
    chains = llm_client | StrOutputParser()
    item_name = chains.invoke([message])
    if not item_name:
        logger.warning(f"LLM未返回主体名称，将使用文件标题{file_title}作为主体名称")
        item_name = file_title
    return item_name

def item_name_embedding(item_name: str) -> tuple[list, dict]:
    result = llm_provider.generate_infra_embeddings([item_name])
    dense_vector = result["dense"][0]
    sparse_vector = result["sparse"][0]
    return dense_vector, sparse_vector

def prepared_item_name_collection():
    milvus_client: MilvusClient= milvus_gateway.client()
    has :bool = milvus_client.has_collection(collection_name = milvus_gateway.item_name_collection)
    if has:
        logger.info(f"主体名称集合{milvus_gateway.item_name_collection}已存在")
        milvus_client.load_collection(collection_name=milvus_gateway.item_name_collection)
        return
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )

    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="pk", datatype=DataType.INT64, nullable=False, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=600)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=600)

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
        collection_name=milvus_gateway.item_name_collection,
        schema=schema,
        index_params=index_params
    )

    milvus_client.load_collection(collection_name=milvus_gateway.item_name_collection)


def insert_item_name_collection(item_name, dense_vector, sparse_vector, file_title):
    milvus_client = milvus_gateway.client()
    result = milvus_client.delete(
        collection_name = milvus_gateway.item_name_collection,
        filter = f'(file_title == "{escape_milvus_string(file_title)}")'
    )
    logger.info(f"已经删除，结果:{result.get('delete_count')}")
    data:dict = {
        "dense_vector": dense_vector,
        "sparse_vector": sparse_vector,
        "file_title": file_title,
        "item_name": item_name
    }
    insert_result = milvus_client.insert(
        collection_name=milvus_gateway.item_name_collection,
        data=data
    )
    logger.info(f"已经插入{item_name}，结果:{insert_result.get('insert_count')}")

def improve_chunks_item_name(chunks, item_name):
    for chunk in chunks:
        chunk["item_name"] = item_name

def recognize_and_index_item_name(state: ImportGraphState) -> ImportGraphState:
    """
    主体识别服务：
    1. 基于 chunks 构造上下文
    2. 调用 LLM 识别 item_name
    3. 将 item_name 回填到 state 和 chunks
    4. 同步写入主体名称索引
    """
    file_title, chunks = validate_and_get_data(state)
    item_name = call_llm_to_recognize_item_name(chunks, file_title)

    dense_vector, sparse_vector = item_name_embedding(item_name)
    prepared_item_name_collection()
    insert_item_name_collection(item_name, dense_vector, sparse_vector, file_title)
    improve_chunks_item_name(chunks, item_name)
    state["item_name"] = item_name
    state["chunks"] = chunks
    return state