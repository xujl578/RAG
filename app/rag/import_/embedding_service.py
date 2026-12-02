from typing import Any

from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import EMBEDDING_BATCH_SIZE
from app.shared.runtime.logger import logger
from app.infra.llm.providers import llm_provider


def validate_and_get_chunks(state:ImportGraphState)->list[dict[str,Any]]:
    chunks: list[dict[str, Any]] = state.get("chunks")
    if not chunks:
        logger.error(f"chunks内容为空，无法进行向量化服务")
        raise ValueError(f"chunks内容为空，无法进行向量化服务")
    return chunks

def batch_chunks_embedding(chunks:list[dict[str,Any]]):
    total = len(chunks)
    for i in range(0, total, EMBEDDING_BATCH_SIZE):
        logger.debug(f"正在处理 {i} / {total}")
        sub_chunks: list[dict[str, Any]] = chunks[i:i + EMBEDDING_BATCH_SIZE]
        item_name_and_content:list[str] = []
        for sub_chunk in sub_chunks:
            item_name_and_content.append(sub_chunk["item_name"] + ":" + sub_chunk["content"])
        result: dict[list[str,Any]] = llm_provider.generate_infra_embeddings(item_name_and_content)
        for sub_index in range(len(sub_chunks)):
            dense_vector = result["dense"][sub_index]
            sub_chunks[sub_index]["dense_vector"] = dense_vector
            sparse_vector = result["sparse"][sub_index]
            sub_chunks[sub_index]["sparse_vector"] = sparse_vector
    logger.info(f"向量化服务完成")







def generate_chunk_embeddings(state: ImportGraphState) -> ImportGraphState:
    """
    向量化服务：
    1. 读取 chunks
    2. 生成 dense_vector / sparse_vector
    3. 将向量结果补充回 chunks
    """
    chunks: list[dict[str, Any]] = validate_and_get_chunks(state)
    batch_chunks_embedding(chunks)
    state["embeddings_content"] = chunks

    return state