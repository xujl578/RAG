import shutil
import time
from pathlib import Path
from app.infra.config.providers import infra_config
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import MINERU_POLL_TIMEOUT_SECONDS, MINERU_MODEL_VERSION, MINERU_DOWNLOAD_TIMEOUT_SECONDS,MINERU_POLL_INTERVAL_SECONDS
from app.shared.runtime.logger import logger, PROJECT_ROOT
import requests
"""
核心参数校验 pdf_path  local_dir
        validates_pdf_paths(state:ImportGraphState) -> tuple[Path,Path]
        3.1 从state中获取pdf_path和local_dir地址 -> str
        3.2 非空校验 如果pdf_path为空 error / raise  | 如果 local_dir为空  给与默认值 项目根地址 / "output" -> state['local_dir'] = local_dir
        3.3 将pdf_path和local_dir转成Path对象,方便后续操作 -> Path
        3.4 检查pdf_path_obj是否真实存在 exists() | is_file() 有效[存在]的文件  不是有效文件 error raise
        3.5 检查local_dir_obj是否是真实存在  is_dir() ! 不是有效 mk_dir()
        3.6 return pdf_path_obj , local_dir_obj
"""
# 核心参数校验：pdf_path  local_dir
def validates_pdf_paths(state:ImportGraphState) -> tuple[Path,Path]:
    # 3.1 从state中获取pdf_path和local_dir地址 -> str
    pdf_path: str = state.get("pdf_path")
    local_dir: str = state.get("local_dir")
    # 3.2 非空校验 如果pdf_path为空 error / raise  | 如果 local_dir为空  给与默认值 项目根地址 / "output" -> state['local_dir'] = local_dir
    if not pdf_path:
        #前因后果关键参数
        logger.error(f"pdf_path 不存在,业务逻辑错误")
        raise ValueError(f"pdf_path 不存在,业务逻辑错误")
    if not local_dir:
        local_dir = PROJECT_ROOT / "output"
        logger.warning(f"local_dir 不存在,使用默认值 {local_dir}")
        state["local_dir"] = str(local_dir)
    #3.3将pdf_path和local_dir转成Path对象, 方便后续操作 -> Path
    pdf_path_obj: Path = Path(pdf_path)
    local_dir_obj: Path = Path(local_dir)
    # 3.4 检查pdf_path_obj是否真实存在 exists() | is_file() 有效[存在]的文件  不是有效文件 error raise
    if not pdf_path_obj.is_file():
        logger.error(f"pdf_path 不存在: {pdf_path},但是没有该文件,业务逻辑错误")
        raise FileNotFoundError(f"pdf_path 不存在: {pdf_path},但是没有该文件,业务逻辑错误")
    # 3.5 检查local_dir_obj是否是真实存在  is_dir() ! 不是有效 mk_dir()
    if not local_dir_obj.is_dir():
        logger.warning(f"local_dir 路径地址为: {local_dir},创建目录 {local_dir},业务继续进行")
        local_dir_obj.mkdir(parents=True, exist_ok=True)
    return pdf_path_obj, local_dir_obj

"""
minerU处理流程 [申请上传文件地址]
        向minerU发起申请,获取上传文件地址
        apply_mineru_get_upload_url(pdf_file_name:str) -> tuple[str,str]
        4.1 组装对应的请求头 (token)
        4.2 组长对应的请求体json数据(请求参数)
        4.3 向对应的接口发起post方式请求,并等待[阻塞]获取结果
        4.4 判断http协议网络状态status_code
        4.5 判断业务状态码code
        4.6 获取目标结果batch_id/upload_url地址
        4.7 返回结果即可
"""

def apply_mineru_get_upload_url(pdf_file_name:str) -> tuple[str,str]:
    #组装对应的请求头 (token)
    token = infra_config.mineru_config.api_key
    url = f"{infra_config.mineru_config.base_url}/file-urls/batch"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    #组装对应的请求体json数据(请求参数)
    data = {
        "files":[
            {"name":pdf_file_name}
        ],
        "model_version":MINERU_MODEL_VERSION,
        "extra_formats":["html"]
    }
    #向对应的接口发起post方式请求,并等待[阻塞]获取结果
    response = requests.post(
         url = url,
         headers=headers,
         json=data,
         timeout=MINERU_POLL_TIMEOUT_SECONDS
     )
    #判断http协议网络状态status_code
    if response.status_code != 200:
        logger.error(f"minerU申请上传文件地址失败: {response.status_code},业务结束")
        raise Exception(f"minerU申请上传文件地址失败: {response.status_code},业务结束")
    #判断业务状态码code
    if response.json().get("code",-1) != 0:
        logger.error(f"minerU申请上传文件地址失败: {response.json().get('code')},业务结束")
        raise Exception(f"minerU申请上传文件地址失败: {response.json().get('code')},业务结束")
    #获取目标结果batch_id/upload_url地址
    batch_id = response.json().get("data", {}).get("batch_id")
    upload_url = response.json().get("data", {}).get("file_urls")[0]
    return batch_id, upload_url

"""
minerU处理流程 [上传文件]
        向指定的文件服务器的地址,上传文件,注意使用的请求方式为put
        upload_file_to_url(upload_url地址:str,pdf_path_obj:Path) -> None:
        5.1 读取上传文件的数据pdf_path_obj->字节的数据
        5.2 向指定的地址发起put请求,传递pdf文件数据
        5.3 判断响应状态码,不是200抛出异常! [本次只需要判断http状态码,不需要判断业务code! 本身就是不是minerU业务接口,文件服务器的上传地址]
"""
def upload_file_to_url(upload_url: str, pdf_path_obj: Path) -> None:
    #5.1 读取上传文件的数据pdf_path_obj->字节的数据
    data = pdf_path_obj.read_bytes()
    # 5.2 向指定的地址发起put请求,传递pdf文件数据
    #response = requests.put(url=upload_url, data=data, timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)
    with requests.Session() as session:
        session.trust_env = False
        response = session.put(url=upload_url, data=data, timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)
    if response.status_code != 200:
        logger.error(f"minerU上传文件失败: {response.status_code},业务结束")
        raise RuntimeError(f"minerU上传文件失败: {response.status_code},业务结束")

"""
 minerU处理流程 [轮询获取解析结果->zip_url]
        通过batch_id轮询获取解析结果,获取的结果是一个url -> zip文件下载的地址   pdf -> minerU解析 -> zip -> zip_url
        poll_mineru_zip_url(batch_id:str) -> str:
        6.1 接收常量参数 临时变量接收值 最大轮询时间 / 轮询间隔时间 / 记录起始时间
        6.2 死循环 while True:
            6.2.1 有没有超过最大等待时间 [1~N]
            6.2.2 向指定的地址请求查询解析状态
            6.2.3 判断网络状态码status_code != 200  [判断是否可以给与机会(5xx),可以等待重试 / 其他的也需要抛出异常终止轮询 ]
            6.2.4 判断业务状态码code != 0 [需要抛出异常终止轮询]
            6.2.5 判断文件的解析状态state
                  done -> zip -> return
                  fail -> 失败 -> raise
                  else -> 休眠 再次请求
"""
def poll_mineru_zip_url(batch_id: str) -> str:
    #6.1 接收常量参数 临时变量接收值 最大轮询时间 / 轮询间隔时间 / 记录起始时间
    max_timeout = MINERU_POLL_TIMEOUT_SECONDS
    interval_time = MINERU_POLL_INTERVAL_SECONDS
    start_time = time.time()
    url = f"{infra_config.mineru_config.base_url}/extract-results/batch/{batch_id}"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {infra_config.mineru_config.api_key}"
    }

    while True:
        #6.2.1 有没有超过最大等待时间 [1~N]
        if time.time() - start_time > max_timeout:
            logger.error(f"minerU轮询获取解析结果超时!等待时间为{time.time() - start_time}秒,最大等待时间: {max_timeout},业务结束")
            raise TimeoutError(f"minerU轮询获取解析结果超时!等待时间为{time.time() - start_time}秒,最大等待时间: {max_timeout},业务结束")
        #6.2.2 向指定的地址请求查询解析状态
        response = requests.get(url = url, headers = header, timeout = MINERU_DOWNLOAD_TIMEOUT_SECONDS)
        #6.2.3判断网络状态码status_code != 200[判断是否可以给与机会(5xx), 可以等待重试 / 其他的也需要抛出异常终止轮询]
        status_code = response.status_code
        if status_code != 200:
            #5xx可以重试
            if 500 <= status_code < 600:
                logger.warning(f"minerU轮询获取解析结果,服务器错误: {status_code},可以重试")
                time.sleep(interval_time)
                continue
            #其余
            else:
                logger.error(f"minerU轮询获取解析结果,出现异常: {status_code},业务结束")
                raise RuntimeError(f"minerU轮询获取解析结果,出现异常: {status_code},业务结束")

        # 6.2.4 判断业务状态码code != 0 [需要抛出异常终止轮询]
        json_data = response.json()
        code = json_data.get("code",-1)
        if code != 0:
            logger.error(f"minerU轮询获取解析结果,业务错误: {code},业务结束")
            raise RuntimeError(f"minerU轮询获取解析结果,业务错误: {code},业务结束")
        #   6.2.5 判断文件的解析状态state
                  #done -> zip -> return
                 # fail -> 失败 -> raise
                  #else -> 休眠 再次请求
        result = json_data.get("data", {}).get("extract_result",[])[0]
        state = result.get("state")
        if state == "done":
            logger.info(f"minerU轮询获取解析结果,文件解析完成")
            return result.get("full_zip_url")
        elif state == "failed":
            # ===== [修改1] 打印 MinerU 返回体里的具体失败原因，便于定位问题 =====
            err_msg = result.get("err_msg") or result.get("msg") or "未知错误"
            logger.error(f"minerU轮询获取解析结果,文件解析失败,原因: {err_msg},完整结果: {result}")
            raise RuntimeError(f"minerU轮询获取解析结果,文件解析失败,原因: {err_msg}")
            # ===== [修改1] 结束 =====
        else:
            logger.info(f"minerU轮询获取解析结果,文件解析中,当前状态为: {state}")
            time.sleep(interval_time)
            continue


"""
 7. 文件的下载和解压
        download_and_extract_md(zip_file_url:str,pdf不带后缀名的名称上stem:str) -> str:
        7.1 向指定的zip下载地址发起请求(get) 响应字节数据(运行内存)
        7.2 创建一个存储zip数据的文件 output / stem_result.zip
        7.3 将字节数据写到zip的文件中 (write_bytes(data))
        7.4 判断文件地址是否存在 output / stem
        7.5 存在先清空,删除
        7.6 真实创建对应的文件夹  output / stem
        7.7 zip文件解压到对应输出文件夹
        7.8 检查输出文件夹中是否存在md文件 没有 -> 终止业务
        7.9 检查md文件是否叫 stem.md , 是直接返回即可 Path -> str
        7.10 再检查叫不叫full.md -> 重命名 -> 新地址返回
        7.11 终止业务

"""
def download_and_extract_md(zip_file_url: str, local_dir_obj: Path, stem: str) -> str:
    #7.1 向指定的zip下载地址发起请求(get) 响应字节数据(运行内存)
    response = requests.get(zip_file_url, timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)
    code = response.status_code
    if code != 200:
        logger.error(f"minerU下载文件失败: {code},业务结束")
        raise RuntimeError(f"minerU下载文件失败: {code},业务结束")
    #7.2 创建一个存储zip数据的文件 output / stem_result.zip
    zip_file_path: Path = local_dir_obj / f"{stem}_result.zip"
    #7.3 将字节数据写到zip的文件中 (write_bytes(data))
    zip_file_path.write_bytes(response.content)
    #7.4 判断文件地址是否存在 output / stem
    zip_file_obj = local_dir_obj / stem
    if zip_file_obj.is_dir():
        logger.warning(f"minerU下载文件,文件夹已存在,清空文件夹")
        shutil.rmtree(zip_file_obj)
    #7.6 真实创建对应的文件夹  output / stem
    zip_file_obj.mkdir(parents=True, exist_ok=True)
    #7.7 zip文件解压到对应输出文件夹
    shutil.unpack_archive(zip_file_path, zip_file_obj)
    #7.8 检查输出文件夹中是否存在md文件 没有 -> 终止业务
    md_list: list[Path] = list(zip_file_obj.rglob("*.md"))
    if not md_list:
        logger.error(f"minerU下载文件,输出文件夹中不存在md文件,业务结束")
        raise RuntimeError(f"minerU下载文件,输出文件夹中不存在md文件,业务结束")
    #7.9 检查md文件是否叫 stem.md , 是直接返回即可 Path -> str
    for md_file in md_list:
        if md_file.name == f"{stem}.md":
            logger.info(f"minerU下载文件,md文件名为: {md_file.name},符合规范")
            return str(md_file)
    #7.10 再检查叫不叫full.md -> 重命名 -> 新地址返回
    temp_md_file: Path = None
    for md_file in md_list:
        if md_file.name == "full.md":
            temp_md_file = md_file
            break

    if temp_md_file:
        temp_md_file = temp_md_file.rename(zip_file_obj / f"{stem}.md")
        logger.info(f"minerU下载文件,md文件名为: {temp_md_file.name},符合规范,已改名为: {stem}.md")
        return str(temp_md_file)
    logger.error(f"minerU下载文件,输出文件夹中不存在md文件,数量为: {len(md_list)},业务结束")
    raise RuntimeError(f"minerU下载文件,输出文件夹中不存在md文件,数量为: {len(md_list)},业务结束")
def parse_pdf_to_markdown(state: ImportGraphState) -> ImportGraphState:
    """
    PDF 解析服务：
    1. 调用 MinerU
    2. 下载并解压解析结果
    3. 获取 Markdown 路径和正文内容
    4. 回写 md_path / md_content / local_dir
    """
    #进行参数合理性校验
    pdf_path_obj, local_dir_obj = validates_pdf_paths(state)
    #向minerU发起申请,获取上传文件地址
    batch_id, upload_url = apply_mineru_get_upload_url(pdf_path_obj.name)
    #向指定的文件地址上传文件数据
    upload_file_to_url(upload_url, pdf_path_obj)
    #轮询获取解析结果
    full_zip_url =  poll_mineru_zip_url(batch_id)
    #下载并解压解析结果
    md_path = download_and_extract_md(full_zip_url, local_dir_obj, pdf_path_obj.stem)
    state["md_path"] = md_path

    # ===== [修改2] 读取 Markdown 正文回写到 state，供后续节点使用 =====
    # state["md_content"] = Path(md_path).read_text(encoding="utf-8")
    # state["local_dir"] = str(local_dir_obj)
    # ===== [修改2] 结束 =====

    return state