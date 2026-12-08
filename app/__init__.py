"""
应用包初始化模块。
在任何子模块导入 torch/transformers 等原生库之前，注入进程级兼容参数。
"""
import os

# 背景：torch 2.10 CPU 版的多线程 OpenMP 并行算子（如 F.embedding 词嵌入查表）
# 在本机 Windows 环境下会间歇性触发原生崩溃（进程退出码 0xC0000005 访问违例，
# 无 Python traceback）。交叉实验结论：默认线程数崩溃率 >50%，OMP=4 仍会崩溃，
# 限制为单线程后全部稳定通过。
# 注意：必须在 torch 加载 OpenMP 运行时之前设置，故放在 app 包初始化中
# （任何 app.* 导入都会最先执行此文件）。硬赋值而非 setdefault，避免外部环境
# 残留的多线程配置重新引入崩溃。
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 附带加固：关闭 transformers 快分词器的 Rust 并行线程池。
# 本项目编码批量小，无性能损失；使用 setdefault 保留外部显式配置。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
