"""
shared/data_source.py — 墨.ML 统一行情数据获取层 (Unified Local-First Market Data Source)

职责：
将分散在 quant-platform、market-monitor、stock-predictor 三处的数据读取逻辑统一收敛。
遵循 Local-First 原则：
1. 本地层（首选）：调用 dataflow.load.load_market("qfq" / "raw")，高性能 Parquet 直接返回；
2. 数据库（回退 1）：优先查询 MySQL stock_prices_akshare (前复权) 或 stock_prices (不复权)；
3. 网络层（回退 2）：Tencent / Sina 接口，明确返回带 source="network_fallback"。

所有返回 DataFrame 统一规范列名：
trade_date (YYYY-MM-DD), open, close, high, low, volume, amount, change_pct, source
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime, date
import pandas as pd
import pymysql

# 动态定位仓库根目录
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.config import MYSQL_CONFIG
from shared.symbols import to_canonical, to_tencent, SymbolError

def get_kline_df(
    symbol: str,
    start: str | date | None = None,
    end: str | date | None = None,
    adjust: str = "qfq",
    columns: list[str] | None = None,
    **kwargs
) -> pd.DataFrame:
    """获取单只股票的日K线数据，严格遵循 Local-First 与前复权规范。
    
    参数:
        symbol: 股票代码（支持 'SH600519', '600519', 'sh600519' 等任意方言）
        start: 起始日期 (如 '2021-01-01' 或 '20210101')
        end: 截止日期 (如 '2026-11-06' 或 '20261106')
        adjust: 复权模式，'qfq' (前复权，默认) 或 'raw' (不复权)
        columns: 需要的字段列表，默认返回全部标准列
    
    返回:
        pd.DataFrame: 包含 trade_date, open, close, high, low, volume, change_pct, source 列
    """
    if start is None and "start_date" in kwargs:
        start = kwargs["start_date"]
    if end is None and "end_date" in kwargs:
        end = kwargs["end_date"]

    def _normalize_date_str(d: str | date | None) -> str | None:
        if d is None:
            return None
        s = str(d).strip().replace("/", "-")
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        return s[:10]

    try:
        canon_code = to_canonical(symbol)
    except Exception:
        canon_code = symbol.upper()

    start_str = _normalize_date_str(start) or "2020-01-01"
    end_str = _normalize_date_str(end)

    # 1. 首选：本地 dataflow parquet 层
    try:
        from dataflow.load import load_market
        layer = "qfq" if adjust == "qfq" else ""
        df = load_market(
            layer,
            codes=[canon_code],
            start=start_str,
            end=end_str,
            columns=columns,
            drop_suspended=False
        )
        if df is not None and not df.empty:
            df = df.sort_values("trade_date").reset_index(drop=True)
            if "source" not in df.columns:
                df["source"] = f"dataflow_{adjust}"
            return df
    except Exception:
        pass

    # 2. 回退 1：MySQL 数据库
    try:
        table = "stock_prices_akshare" if adjust == "qfq" else "stock_prices"
        conn = pymysql.connect(**{**MYSQL_CONFIG, "database": "finance_db_v2", "autocommit": True})
        cur = conn.cursor()
        
        sql = f"SELECT trade_date, open_price as open, close_price as close, high_price as high, low_price as low, volume, change_pct FROM {table} WHERE stock_code = %s"
        params = [canon_code]
        if start_str:
            sql += " AND trade_date >= %s"
            params.append(start_str)
        if end_str:
            sql += " AND trade_date <= %s"
            params.append(end_str)
        sql += " ORDER BY trade_date ASC"
        
        cur.execute(sql, params)
        rows = cur.fetchall()
        conn.close()
        
        if rows:
            df = pd.DataFrame(rows, columns=["trade_date", "open", "close", "high", "low", "volume", "change_pct"])
            df["source"] = f"mysql_{table}"
            return df
    except Exception:
        pass

    # 3. 回退 2：网络源（Tencent / Sina）
    try:
        from dataflow import fetch_market as fm
        tc = to_tencent(canon_code)
        raw = fm.from_tencent(tc, start_str, end_str or "")
        norm = fm.normalize(tc, raw, "tencent")
        if norm is not None and not norm.empty:
            norm["source"] = "network_tencent"
            return norm
    except Exception:
        pass

    return pd.DataFrame(columns=["trade_date", "open", "close", "high", "low", "volume", "change_pct", "source"])
