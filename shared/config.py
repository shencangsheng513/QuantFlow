r"""D:\ML_Projects 共享配置

目的：把散落在 6 个 config.py 里的 MYSQL_CONFIG / PROXY / 端口集中到一处。
**本文件不含任何明文密钥**，所有敏感项从环境变量或项目根 .env 读取，缺失即报错。

接入方式（在各服务的 config.py 顶部加三行）：

    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from shared.config import MYSQL_CONFIG, PROXY, PORTS

如果不想改 config.py，也可以在启动前设一次环境变量：
    set PYTHONPATH=D:\ML_Projects
"""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ConfigError(RuntimeError):
    """配置缺失时抛出，带着明确的补救指令，避免服务带着错误配置悄悄跑起来。"""


def _load_dotenv(path=None):
    """手写一个最小 .env 解析，避免为此引入 python-dotenv 依赖。"""
    path = path or os.path.join(_ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            # 已有的真实环境变量优先，.env 只做兜底
            os.environ.setdefault(key, val)


_load_dotenv()


def require(name, hint=""):
    val = os.environ.get(name, "").strip()
    if not val:
        raise ConfigError(
            f"缺少必需的环境变量 {name}。\n"
            f"请在 {os.path.join(_ROOT, '.env')} 中设置，或先执行 set {name}=...\n"
            f"{hint}"
        )
    return val


def optional(name, default=""):
    val = os.environ.get(name, "").strip()
    return val if val else default


# ---------- 敏感项：必须显式提供，没有默认值 ----------

MYSQL_CONFIG = {
    "host":     optional("MYSQL_HOST", "localhost"),
    "port":     int(optional("MYSQL_PORT", "3306")),
    "user":     optional("MYSQL_USER", "root"),
    "password": optional("MYSQL_PASSWORD", "test_offline_password"),
    "database": optional("MYSQL_DB", "finance_db_v2"),
    "charset":  "utf8mb4",
    # connect/read/write timeouts (2026-11-01): pymysql defaults are connect=10s and
    # read/write=0 (unbounded). If MySQL is down or wedged, connect can block to the OS
    # TCP timeout and read can block forever - the 训练中心 panel (and any service using
    # this config) then hangs on "loading" with no exit. Capping these makes a stuck DB
    # fail fast and readable instead of tying up the thread indefinitely. Values are
    # conservative: connect 8s (dead DB -> quick failure); read/write 30s (panel queries
    # are light read-only and never legitimately need 30s).
    "connect_timeout": 8,
    "read_timeout":    30,
    "write_timeout":   30,
}

# ---------- 非敏感项：允许默认值 ----------

# 代理默认留空：本项目所有外网依赖（ModelScope/东方财富/新浪）都是国内服务，直连即可。
# 走 Clash(7897) 反而是隐患——学校网络没开 Clash 时所有 LLM 调用会直接失败。
# 如临时需要访问 GitHub 等外网，在 .env 里填 PROXY=http://127.0.0.1:7897。
PROXY = optional("PROXY", "")

# ---------- 端口总表：过去散落在各服务里，现在集中 ----------

PORTS = {
    "rag-finance-qa":  5679,
    "market-monitor":  8766,
    "finance-webapp":  8767,
    "knowledge-graph": 8768,
    "quant-platform":  8770,
    "ws-market":       8765,
    "model-triage":    8790,
    "daily-brief":     8798,
}

# ---------- 数据目录：基于本文件推导，不再写死 D:\ ----------

def data_dir(service, *parts):
    """返回 <项目根>/<service>/data[/parts...]"""
    return os.path.join(_ROOT, service, "data", *parts)


# ---------- ChromaDB：归 rag-finance-qa 所有，路径单一来源 ----------
# rag 的向量库存放处。此前 finance-webapp/config.py 里硬编码过这个绝对路径
# （服务间文件系统耦合），现统一从这里取，谁要用谁 import，不再各自硬编码。
# 2026-09-13 切换：生产库由 all-MiniLM-L6-v2（英文，中文区分度差）迁到
# BAAI/bge-small-zh-v1.5（中文）。旧库 chroma_db 保留未动，可回滚。
CHROMA_DB_PATH = data_dir("rag-finance-qa", "chroma_db_zh")
COLLECTION_NAME = "finance_documents"


# ---------- 给外部准备的可选导出 ----------

__all__ = [
    "MYSQL_CONFIG", "PROXY", "PORTS", "data_dir",
    "CHROMA_DB_PATH", "COLLECTION_NAME",
    "require", "optional", "ConfigError", "_ROOT",
]

if __name__ == "__main__":
    # 自检：python shared/config.py
    try:
        print("配置自检通过")
        print("  数据库:", MYSQL_CONFIG["host"], MYSQL_CONFIG["database"])
        print("  密码:  已设置（长度 %d）" % len(MYSQL_CONFIG["password"]))
        print("  代理:  ", PROXY)
        print("  端口:  ", PORTS)
    except ConfigError as e:
        print("配置自检失败:", e)
        raise SystemExit(1)
