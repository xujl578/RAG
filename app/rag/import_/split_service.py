import json
from pathlib import Path
from typing import Any
import re

from app.rag.import_.config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MIN, CHUNK_MAX_SIZE
from app.shared.runtime.logger import logger
from app.process.import_.agent.state import ImportGraphState
from langchain_text_splitters import RecursiveCharacterTextSplitter




def validate_and_get_data(state: ImportGraphState) -> tuple[str, str, Path]:
    """
    校验并获取文档切分所需的输入数据。

    从 ImportGraphState 中提取 md_content、md_path、file_title，
    执行非空校验与文件存在性校验，并在缺失时进行兜底填充：
      - md_path 为空或对应文件不存在时抛出 ValueError；
      - md_content 为空时，尝试从 md_path 指向的文件中读取；
      - file_title 为空时，默认使用文件主名（stem）作为标题。

    Args:
        state: 导入流程的状态字典，需包含 md_content、md_path、file_title 字段。

    Returns:
        tuple[str, str, Path]: (md_content, file_title, md_path_obj)
            - md_content: 文档的 Markdown 文本内容
            - file_title: 文档标题
            - md_path_obj: 文档文件路径的 Path 对象

    Raises:
        ValueError: md_path 为空、路径对应文件不存在、或 md_content 为空且文件读取失败时抛出。
    """
    # ---------- 从状态中提取原始字段 ----------
    md_content: str = state.get("md_content")
    md_path: str = state.get("md_path")
    file_title: str = state.get("file_title")

    # ---------- md_path 非空校验 ----------
    if not md_path:
        logger.error("md_path is None")
        raise ValueError("md_path is None")

    # ---------- md_path 对应文件存在性校验 ----------
    md_path_obj: Path = Path(md_path)
    if not md_path_obj.is_file():
        logger.error("md_path is not a file: {}", md_path)
        raise ValueError(f"md_path is not a file: {md_path}")

    # ---------- md_content 兜底：为空时从文件读取 ----------
    if not md_content:
        md_content = md_path_obj.read_text(encoding="utf-8")
        if not md_content:
            logger.error("md_content is None after reading file: {}", md_path)
            raise ValueError("md_content is None")
        # 回写至 state，供后续节点使用
        state["md_content"] = md_content

    # ---------- file_title 兜底：为空时使用文件名（不含扩展名） ----------
    if not file_title:
        file_title = md_path_obj.stem
        logger.warning("file_title为空，默认使用md文件名 {}", file_title)

    return md_content, file_title, md_path_obj


def document_split_by_title(md_content: str) -> list[dict[str, Any]]:
    """
    按 Markdown 标题层级（# ~ ######）对文档进行一级粗切。

    逐行扫描 Markdown 内容，识别标题行作为分割边界，将标题及其后续非标题内容
    聚合为一个 chunk。代码块（``` 或 ~~~）内部的 # 行不会被误判为标题。

    切分规则：
      - 标题行：匹配正则 `^\\s*#{1,6}\\s.+` 且不在代码块内；
      - 每个 chunk 包含一个标题和紧随其后的若干内容行（至少一行正文）；
      - 文档末尾残留的未闭合 chunk 会被补入结果；
      - 仅有标题行而无正文内容的段落不会生成 chunk。

    Args:
        md_content: 完整的 Markdown 文档文本。

    Returns:
        list[dict[str, Any]]: 切分结果列表，每个元素结构为：
            {
                "title":   str,   # 标题行原文（含 # 前缀）
                "content": str    # 标题 + 该段落全部正文，以 \\n 拼接
            }
    """
    # 最终切分结果：每个元素代表一个标题段落
    chunks_title: list[dict[str, Any]] = []

    # 当前正在累积的段落标题（None 表示尚未遇到标题）
    current_title: str | None = None

    # 当前段落包含的所有行（含标题行本身）
    current_title_lines: list[str] = []

    # 标记是否处于代码块内部（``` 或 ~~~ 围成的区域）
    is_code_block = False

    # 按换行符拆分为逐行处理
    md_content_lines = md_content.split("\n")

    # 标题匹配正则：允许行首空白，匹配 1~6 个 # 后跟空格和非空内容
    title_re = re.compile(r'^\s*#{1,6}\s.+')

    for line in md_content_lines:
        line = line.strip()

        # 跳过空行，不参与任何逻辑
        if not line:
            logger.debug("line is empty")
            continue
        logger.debug("当前行有内容, 继续处理")

        # ---------- 代码块边界检测 ----------
        # 遇到 ``` 或 ~~~ 起始/结束标记时，切换代码块状态并将该行保留在内容中
        if line.startswith("```") or line.startswith("~~~"):
            current_title_lines.append(line)
            is_code_block = not is_code_block
            continue

        # ---------- 标题行处理（仅在代码块外生效） ----------
        match = title_re.match(line)
        if not is_code_block and match:
            # 遇到新标题前，先将上一个已完整积累的段落存入结果
            # 条件：已有标题 且 行数 > 1（即标题之外还有正文内容）
            if current_title and len(current_title_lines) > 1:
                chunks_title.append(
                    {
                        "title": current_title,
                        "content": "\n".join(current_title_lines),
                    }
                )

            # 处理文档开头无标题但有散落正文的边界情况：
            # 将已积累的无主行与当前标题行合并，作为新段落起点
            if not current_title and len(current_title_lines) > 0:
                current_title_lines.append(line)
                current_title = line
                continue

            # 正常情况：重置为新段落，以当前标题行作为起点
            current_title = line
            current_title_lines = [line]
        else:
            # ---------- 普通正文行 ----------
            # 非标题行（或代码块内的 # 行）直接追加到当前段落内容中
            current_title_lines.append(line)

    # ---------- 文档末尾收尾 ----------
    # 处理最后一个段落（循环结束时未触发新标题的情况）
    if current_title and len(current_title_lines) > 1:
        chunks_title.append(
            {
                "title": current_title,
                "content": "\n".join(current_title_lines),
            }
        )

    logger.info("文档切分完成，共 {} 个标题", len(chunks_title))
    return chunks_title

def improve_chunk_size(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    优化 chunk 大小：对超长文本进行二次细切，再对过小片段进行合并。

    处理流程：
      1. 遍历所有 chunk，若内容长度超过阈值（600 字符），调用 _content_split 进行细切；
      2. 未超过阈值的 chunk 原样保留；
      3. 细切完成后，调用 _content_merge 将相邻且同父标题的过小 chunk 合并，
         使其长度落在 [CHUNK_MIN, CHUNK_MAX_SIZE] 区间内。

    Args:
        chunks: 一级标题粗切后的 chunk 列表，每个元素包含 "title" 和 "content" 字段。

    Returns:
        list[dict[str, Any]]: 经过细切与合并优化后的最终 chunk 列表，
            细切产生的子 chunk 会额外包含 "parent_title"、"title"（带序号）、"part" 字段。
    """
    logger.info("开始优化 chunk 大小: 现在有 {} 个 chunk", len(chunks))

    final_chunks: list[dict[str, Any]] = []

    # ---------- 第一阶段：按内容长度判断是否需要二次细切 ----------
    for chunk in chunks:
        if len(chunk.get("content")) > 600:
            # 超长 chunk → 使用 RecursiveCharacterTextSplitter 按分隔符优先级细切
            final_chunks.extend(_content_split(chunk))
        else:
            # 长度正常的 chunk → 原样保留
            final_chunks.append(chunk)

    logger.info("chunk 按标题细切,未进行合并, 现在有 {} 个 chunk", len(final_chunks))

    # ---------- 第二阶段：合并相邻的过小 chunk ----------
    final_chunks = _content_merge(final_chunks)

    logger.info("chunk 按标题细切并合并, 现在有 {} 个 chunk", len(final_chunks))
    return final_chunks


def _content_split(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """
    对单个超长 chunk 进行基于分隔符优先级的二次细切。

    使用 LangChain 的 RecursiveCharacterTextSplitter，按 ["\\n\\n", "\\n", "。"]
    的优先级递归切分正文内容（去除标题行后的部分）。每个子 chunk 都会重新拼接
    标题前缀，以保证语义完整性，并附带序号标记。

    Args:
        chunk: 待切分的单个 chunk 字典，需包含 "title" 和 "content" 字段。

    Returns:
        list[dict[str, Any]]: 细切后的子 chunk 列表，每个子 chunk 结构为：
            {
                "parent_title": str,  # 原始标题（用于后续合并判断）
                "title":        str,  # 标题_序号，如 "## 概述_1"
                "part":         int,  # 片段序号，从 1 开始
                "content":      str,  # 标题前缀 + 正文片段
            }
    """
    current_title_chunks: list[dict[str, Any]] = []

    content: str = chunk.get("content")
    title = chunk.get("title")

    # 去掉正文中的标题行（标题 + 紧跟的换行符），仅保留纯正文用于切分
    content = content[len(title) + 1:]

    # 构建标题前缀，后续每个子 chunk 都会拼接此前缀以保持上下文完整
    pre_fix = title + "\n"

    # chunk_size 需扣除标题前缀占用的字符数，确保总长度不超过配置上限
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。"],  # 分隔符优先级：段落 > 换行 > 句号
        chunk_size=CHUNK_SIZE - len(pre_fix),
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks_list = text_splitter.split_text(content)

    # 遍历切分结果，组装带元信息的子 chunk
    for i, chunk_content in enumerate(chunks_list, start=1):
        sub_chunk = {
            "parent_title": title,          # 保留原始父标题，供合并阶段判断归属
            "title": f"{title}_{i}",        # 带序号的子标题，唯一标识该片段
            "part": i,                      # 片段序号（1-based）
            "content": pre_fix + chunk_content,  # 拼接标题前缀，保证独立可读性
        }
        current_title_chunks.append(sub_chunk)

    logger.info("chunk 按标题细切: '{}', 生成 {} 个子 chunk", title, len(current_title_chunks))
    return current_title_chunks


def _content_merge(final_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    合并相邻的过小 chunk，使其长度达到 CHUNK_MIN 以上（但不超过 CHUNK_MAX_SIZE）。

    合并规则：
      - 当前 base_chunk 长度 < CHUNK_MIN 时才尝试合并；
      - 仅当 base_chunk 与 next_chunk 属于同一 parent_title 时才允许合并；
      - 合并后总长度不得超过 CHUNK_MAX_SIZE，否则将 base_chunk 独立输出并开始新的 base_chunk；
      - 不同 parent_title 或已达 CHUNK_MIN 的 chunk 直接输出。

    Args:
        final_chunks: 细切后（或原样保留）的有序 chunk 列表。

    Returns:
        list[dict[str, Any]]: 合并优化后的 chunk 列表。
    """
    chunks: list[dict[str, Any]] = []

    # base_chunk 作为当前正在累积/观察的 chunk，next_chunk 作为待尝试合并的对象
    base_chunk: dict[str, Any] | None = None

    logger.info("开始合并 chunk: 输入 {} 个 chunk", len(final_chunks))

    for next_chunk in final_chunks:
        # 初始化：第一个 chunk 直接作为 base_chunk
        if not base_chunk:
            base_chunk = next_chunk
            continue

        # 判断当前 base_chunk 是否过小（未达到 CHUNK_MIN）
        if len(base_chunk.get("content")) < CHUNK_MIN:
            # 同一父标题下的相邻片段才允许合并
            if base_chunk.get("parent_title") and base_chunk.get("parent_title") == next_chunk.get("parent_title"):
                # 合并后长度不超过上限则执行拼接
                if (len(base_chunk.get("content")) + len(next_chunk.get("content"))) <= CHUNK_MAX_SIZE:
                    base_chunk["content"] += "\n" + next_chunk["content"]
                else:
                    # 超出上限：先将 base_chunk 输出，再以 next_chunk 开始新一轮累积
                    chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                # 父标题不同，无法合并，直接输出 base_chunk
                chunks.append(base_chunk)
                base_chunk = next_chunk
        else:
            # base_chunk 长度已达标，无需合并，直接输出
            chunks.append(base_chunk)
            base_chunk = next_chunk

    # 收尾：处理循环结束后仍留在 base_chunk 中的最后一个片段
    if base_chunk:
        chunks.append(base_chunk)

    logger.info("chunk 合并完成, 输出 {} 个 chunk", len(chunks))
    return chunks


def append_chunk_meta_data(chunks: list[dict[str, Any]], file_title: str) -> None:
    """
    为所有 chunk 补充全局元数据字段。

    补充内容：
      - file_title：所属文档标题（所有 chunk 共享）；
      - part：片段序号，未设置时默认为 1（适用于未经细切的一级 chunk）；
      - parent_title：父级标题，未设置时回退为 chunk 自身的 title。

    Args:
        chunks: 待补充元数据的 chunk 列表（原地修改）。
        file_title: 当前文档的标题字符串。
    """
    for chunk in chunks:
        # 统一标注所属文件标题，便于下游检索与溯源
        chunk["file_title"] = file_title

        # 未经细切的 chunk 没有 part 字段，默认视为第 1 部分
        if "part" not in chunk:
            chunk["part"] = 1

        # 未经细切的 chunk 没有 parent_title 字段，默认其自身标题即为父标题
        if "parent_title" not in chunk:
            chunk["parent_title"] = chunk["title"]

    logger.info("chunk 元数据补充完成, 共 {} 个 chunk", len(chunks))


def backup_chunks_json(chunks: list[dict[str, Any]], md_path_obj: Path) -> None:
    """
    将切分后的 chunks 序列化为 JSON 文件进行本地备份，便于调试与人工校验。

    备份路径：与源 Markdown 文件同目录下的 chunks.json。

    Args:
        chunks: 待备份的 chunk 列表。
        md_path_obj: 源 Markdown 文件的 Path 对象，用于定位备份目录。
    """
    # 构建备份文件路径：源文件所在目录 / chunks.json
    chunks_json_obj: Path = md_path_obj.parent / "chunks.json"

    # 以 UTF-8 编码写入 JSON，保留中文，使用 4 空格缩进便于阅读
    chunks_json_obj.write_text(
        data=json.dumps(chunks, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    logger.info("chunk json 备份完成, 路径为 {}", chunks_json_obj)

def split_document(state: ImportGraphState) -> ImportGraphState:
    """
    文档切分服务：
    1. 按标题层级做一级粗切
    2. 对超长文本做二次细切
    3. 构造 chunks 列表
    4. 回写 chunks
    """
    #参数校验
    md_content, file_title, md_path_obj = validate_and_get_data(state)
    title_chunks = document_split_by_title(md_content)
    chunks = improve_chunk_size(title_chunks)
    append_chunk_meta_data(chunks, file_title)
    backup_chunks_json(chunks, md_path_obj)
    state["chunks"] = chunks


    return state