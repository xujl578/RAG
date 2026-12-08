from enum import StrEnum
from pathlib import Path
import re
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import IMAGE_CONTEXT_CHAR_LENGTH, SUPPORTED_IMAGE_EXTENSIONS
from app.shared.runtime.logger import logger
from app.infra.llm.providers import llm_provider
from app.shared.runtime.load_prompt import load_prompt
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from mimetypes import guess_type
from minio import Minio
from app.infra.object_storage.minio_gateway import minio_gateway
import base64
from minio.deleteobjects import DeleteObject
"""
1. 获取核心参数和数据校验
        目标: state 获取: md_path_obj images_path_obj md_content
        validates_and_get_data(state:ImportGraphState) -> tuple[str,Path,Path]
        1.1 获取md_path参数从state
        1.2 md_path的非空校验
        1.3 转成md_path_obj Path对象,做存在性校验! is_file()
        1.4 使用md_path对象读取md_content,更新state
        1.5 md_path_obj可以获取images path地址
        1.6 顺序返回 return md_content,..

"""
def validates_and_get_data(state: ImportGraphState) -> tuple[str, Path, Path]:
    # 1.1 获取md_path参数从state
    md_path : str = state.get("md_path")
    # 1.2 md_path的非空校验
    if not md_path:
        logger.error("md_path 内容为空, 请检查")
        raise ValueError("md_path 内容为空, 请检查")
    # 1.3 转成md_path_obj Path对象,做存在性校验! is_file()
    md_path_obj: Path = Path(md_path)
    if not md_path_obj.is_file():
        logger.error("md_path 对象不存在, 请检查")
        raise ValueError("md_path 对象不存在, 请检查")
    # 1.4 使用md_path对象读取md_content,更新state
    md_content: str = md_path_obj.read_text(encoding="utf-8")
    state["md_content"] = md_content
    # 1.5 md_path_obj可以获取images path地址
    images_path_obj: Path = md_path_obj.parent / "images"
    # 1.6 顺序返回 return md_content,..
    return md_content, md_path_obj, images_path_obj

"""
 读取md中使用图片的信息 上下文和图片的本身路径
        从images中获取图片地址(Path),使用正则在md_content中查找和匹配,匹配到以后,获取上下文信息
        传递: images_path_obj  md_content  获取: 图片名 Path.name  图片Path对象  图片上文 图片下文   [(图片名字str,图片Path对象,(上文,下文))]
        scan_images_info(images_path_obj:Path,md_content:str) -> list[tuple[str,Path,tuple[str,str]]]
        2.1 获取images下的所有图片Path对象 [列表/生成器]
        2.2 循环每一张图片对象
            2.2.1 定义这个图片的正则规则
            2.2.2 使用正则到md_content中进行匹配
            2.2.3 检查是否匹配 Match是否为空
            2.2.4 获取对应上下信息
            2.2.5 组装当前的数据元组 (图片名字str,图片Path对象,(上文,下文)) 添加到大的列表
        2.3 返回列表数据
"""
def  scan_images_info(images_path_obj:Path,md_content:str) -> list[tuple[str,Path,tuple[str,str]]]:
     #2.1 获取images下的所有图片Path对象 [列表/生成器]
     generator = images_path_obj.iterdir()
     images_info_list : list[tuple[str,Path,tuple[str,str]]] = []
     for image_file_obj in generator:
         if image_file_obj.suffix not in SUPPORTED_IMAGE_EXTENSIONS:
             logger.debug(f"图片 {image_file_obj.name} 不是图片,在 md_content 中未找到")
             continue
         image_name = image_file_obj.name
         match = re.search(r"\!\[.*?\]\(.*?"+re.escape(image_name)+".*?\)", md_content)
         if not match:
             logger.debug(f"图片 {image_name} 在 md_content 中未找到")
             continue
         #获取对应上下信息
         start = match.start()
         end = match.end()
         pre_context = md_content[max(0, start-IMAGE_CONTEXT_CHAR_LENGTH):start]
         post_context = md_content[end + 1:min(len(md_content), end+IMAGE_CONTEXT_CHAR_LENGTH)]
         images_info_list.append((image_name, image_file_obj, (pre_context, post_context)))
     logger.info(f"找到 {len(images_info_list)} 张图片")
     return images_info_list

"""


"""

def summary_image_info(images_info_list: list[tuple[str, Path, tuple[str, str]]], root_folder: str) -> dict[str, str]:
    """
    调用视觉大模型为 Markdown 中的图片生成语义摘要。

    处理流程:
        1. 初始化视觉多模态模型
        2. 遍历每张图片，读取图片并编码为 base64
        3. 结合图片上下文信息构建提示词(HumanMessage)
        4. 调用视觉模型生成图片描述摘要
        5. 将结果汇总为 {图片名: 摘要文本} 字典返回

    Args:
        images_info_list: 图片信息列表，每项为 (图片文件名, 图片Path对象, (上文, 下文))
        root_folder: 根文件夹名称，用于提示词中提供项目上下文

    Returns:
        dict[str, str]: 图片文件名到其视觉摘要文本的映射
    """
    # 初始化视觉模型 & 结果容器
    images_summary: dict[str, str] = {}
    vision_model = llm_provider.vision_chat()

    # 遍历图片信息列表，逐张生成摘要
    for image_name, image_path_obj, image_context in images_info_list:
        # 加载提示词模板，注入图片上下文和根目录信息
        image_des = load_prompt("image_summary", image_content=image_context, root_folder=root_folder)

        # 推断图片 MIME 类型并读取图片字节转为 base64
        image_type = guess_type(image_name)[0]
        image_base64 = base64.b64encode(image_path_obj.read_bytes()).decode("utf-8")

        # 构建多模态消息：文本提示 + base64 图片
        message = HumanMessage(
            content=[
                {"type": "text", "text": image_des},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image_type};base64,{image_base64}"},
                },
            ]
        )

        # 调用视觉模型并解析为纯文本摘要
        chains = vision_model | StrOutputParser()
        summary = chains.invoke([message])

        images_summary[image_name] = summary
        logger.debug(f"图片 {image_name} 的摘要是: {summary}")

    logger.info(f"所有图片的摘要生成完成,数量为: {len(images_summary)}")
    return images_summary


"""
图片上传到文件服务器获取服务器中网络地址  图片 = 网络地址 dict {图片的名字: 網絡地址 , 图片的名字: 網絡地址 }
        将图片传递到文件服务器,获取图片的网络地址信息! 最终返回也是一个dict(key=>图片名,value=>网络地址)
        upload_image_to_minio(image_info:list[tuple[str,Path,tuple[str,str]]],stem) -> dict[str,str]:
        4.1 前置准备工作 获取minio_client / 创建一个存储结果的dict
        4.2 根据桶信息查询对应旧图片对象
        4.3 批量删除旧图片对象
        4.4 循环处理每一张图片  for image_name,image_path_obj,_ in image_info:
            4.5 单次循环的异常处理,失败,跳过图片即可,进行下一张!
            4.6 调用minio_client.fput方法将图片上传到minio服务器
            4.7 根据信息调用infra构建图片的访问地址
            4.8 将图片访问地址存储到dict image_name | image_url
        4.9 最终返回dict数据


"""
def upload_image_to_minio(image_info: list[tuple[str, Path, tuple[str, str]]], stem: str) -> dict[str, str]:
    """
    将 Markdown 中引用的图片批量上传至 MinIO 对象存储，并返回图片的网络访问地址映射。

    处理流程:
        1. 初始化 MinIO 客户端及结果字典
        2. 查询并清理同一 stem 目录下已有的旧图片对象（避免重复残留）
        3. 遍历图片信息列表，逐张执行上传操作
        4. 单次上传失败时记录错误并跳过，不中断整体流程
        5. 上传成功后通过 minio_gateway 构建可访问的网络 URL
        6. 汇总所有 {图片名: 网络地址} 映射并返回

    Args:
        image_info: 图片信息列表，每项为 (图片文件名, 图片Path对象, (上文, 下文))。
                    第三个元素（上下文）在本函数中未使用，仅用于保持数据结构统一。
        stem: Markdown 文件名（不含扩展名），用作 MinIO 对象路径中的目录层级标识。

    Returns:
        dict[str, str]: 图片文件名到其 MinIO 网络访问地址的映射。
                        上传失败的图片不会包含在返回结果中。
    """
    # 4.1 前置准备工作：获取 minio_client / 创建存储结果的字典
    image_url_dict: dict[str, str] = {}
    minio_client: Minio = minio_gateway.client()

    # 4.2 根据桶信息查询对应 stem 目录下的旧图片对象
    objects = minio_client.list_objects(
        bucket_name=minio_gateway.bucket_name,
        prefix=minio_gateway.image_dir[1:] + "/" + stem,
        recursive=True,
    )

    # 4.3 批量删除旧图片对象（清理历史残留，确保重新导入时不产生脏数据）
    if objects:
        delete_object_list = [DeleteObject(obj.object_name) for obj in objects]
        errors = minio_client.remove_objects(
            bucket_name=minio_gateway.bucket_name,
            delete_object_list=delete_object_list,
        )
        for error in errors:
            logger.error(f"Error occurred when removing objects: {error}")

    # 4.4 循环处理每一张图片，执行上传并构建访问地址
    for image_name, image_path_obj, _ in image_info:
        try:
            # 4.6 调用 minio_client.fput_object 将图片上传至 MinIO 服务器
            minio_client.fput_object(
                bucket_name=minio_gateway.bucket_name,
                object_name=minio_gateway.image_dir + "/" + stem + "/" + image_name,
                file_path=str(image_path_obj),
                content_type=guess_type(image_name)[0],
            )
            # 4.7 根据上传信息调用 infra 构建图片的外部访问地址
            url = minio_gateway.build_image_url(stem, image_name)
            # 4.8 将图片访问地址存储到结果字典: image_name -> image_url
            image_url_dict[image_name] = url
            logger.debug(f"图片 {image_name} 的网络地址是: {url}")
        except Exception as e:
            # 4.5 单次循环的异常处理：上传失败时记录错误并跳过该图片，继续下一张
            logger.error(f"Error occurred when uploading image {image_name}: {e}")
            continue

    # 4.9 最终返回 image_name -> network_url 的字典数据
    logger.info(f"所有图片上传完成,数量为: {len(image_url_dict)}")
    return image_url_dict

def replace_old_md_content(md_content:str, image_url_dict:dict[str, str],images_summary:dict[str, str]) -> str:
    for image_name, image_url in image_url_dict.items():
        summary = images_summary.get(image_name)
        image_re = re.compile(r"\!\[.*?\]\(.*?"+re.escape(image_name)+".*?\)")
        md_content = image_re.sub(lambda _: f"![{summary}]({image_url})", md_content)
    return md_content

def backup_md_return_path(md_content:str, md_path_obj:Path) -> str:
    new_md_path_obj:Path = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")
    new_md_path_obj.write_text(md_content, encoding="utf-8")
    return str(new_md_path_obj)

def enrich_markdown_images(state: ImportGraphState) -> ImportGraphState:
    """
    Markdown 图片增强服务：
    1. 扫描 Markdown 中的图片
    2. 调用多模态模型生成图片说明
    3. 上传图片到 MinIO
    4. 替换 Markdown 图片地址并回写 md_content
    """
    md_content, md_path_obj, images_path_obj = validates_and_get_data(state)
    # 没有images目录或md没有图片, 直接返回
    if not images_path_obj.is_dir() or not list(images_path_obj.iterdir()):
        logger.info(f"md文件中{md_path_obj}没有图片, 不需要生成图片说明")
        return state
    images_info_list: list[tuple[str,Path,tuple[str,str]]] = scan_images_info(images_path_obj, md_content)
    # 调用多模态模型生成图片说明
    images_summary: dict[str, str] = summary_image_info(images_info_list, md_path_obj.stem)
    image_url_dict: dict[str, str] = upload_image_to_minio(images_info_list, md_path_obj.stem)
    new_md_content = replace_old_md_content(md_content, image_url_dict, images_summary)
    new_md_path = backup_md_return_path(new_md_content, md_path_obj)
    state["md_path"] = new_md_path
    state["md_content"] = new_md_content
    return state