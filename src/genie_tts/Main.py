import logging
import os
from rich.logging import RichHandler
import onnxruntime
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
onnxruntime.set_default_logger_severity(3)

# 可选：若已下载本地模型/代理，可通过环境变量传入，避免硬编码阻塞
# HUBERT_MODEL_PATH / ROBERTA_ONNX_PATH / ROBERTA_MODEL_ID / HF_ENDPOINT / http_proxy / https_proxy

# 强制日志输出到控制台，默认 DEBUG 便于调试前端/G2P
logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
    force=True,
)

from .Client import Client


if __name__ == "__main__":
    cmd_client: Client = Client()
    cmd_client.run()
