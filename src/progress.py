"""训练进度日志：统一的时间戳、标准输出和可选文件输出。

训练代码只调用 progress.log(message)；
入口脚本只调用 progress.configure(path) 和 progress.close()。
"""

from datetime import datetime
from pathlib import Path

_LOG_FILE = None


def configure(log_path=None):
    """开始把日志同时写到标准输出和 log_path；传 None 则只写标准输出。"""
    global _LOG_FILE
    close()
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _LOG_FILE = open(path, "w", encoding="utf-8", buffering=1)


def log(message):
    """输出一行带时间戳的日志，同时写标准输出和已配置的文件。"""
    line = (
        f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
    )
    print(line, flush=True)
    if _LOG_FILE is not None:
        _LOG_FILE.write(line + "\n")
        _LOG_FILE.flush()


def close():
    """关闭日志文件；可以重复调用。"""
    global _LOG_FILE
    if _LOG_FILE is not None:
        _LOG_FILE.close()
        _LOG_FILE = None
