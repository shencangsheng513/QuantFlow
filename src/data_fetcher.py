"""数据抓取模块 - 从多个数据源获取真实股票数据"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import pandas as pd
import numpy as np
import pymysql
import time
from config import MYSQL_CONFIG, PROXY


# ===== 东方财富 API 获取 A 股数据 =====

def fetch_eastmoney_kline(stock_code, start_date="20210101", end_date="20251231"):
    """获取A股日K线数据（优先通过 shared.data_source 本地层读取，网络兜底）"""
    # 1. 优先尝试 shared.data_source (本地前复权 Parquet 毫秒级直接读取，彻底杜绝东财网络封禁)
    try:
        from shared.data_source import get_kline_df
        s_str = str(start_date)
        e_str = str(end_date)
        s_date = f"{s_str[:4]}-{s_str[4:6]}-{s_str[6:]}" if len(s_str) == 8 else s_str
        e_date = f"{e_str[:4]}-{e_str[4:6]}-{e_str[6:]}" if len(e_str) == 8 else e_str
        df = get_kline_df(stock_code, start=s_date, end=e_date, adjust="qfq")
        if df is not None and not df.empty:
            out = pd.DataFrame()
            out["trade_date"] = df["trade_date"].astype(str)
            out["open_price"] = df["open_price"] if "open_price" in df.columns else df["open"]
            out["close_price"] = df["close_price"] if "close_price" in df.columns else df["close"]
            out["high_price"] = df["high_price"] if "high_price" in df.columns else df["high"]
            out["low_price"] = df["low_price"] if "low_price" in df.columns else df["low"]
            out["volume"] = df["volume"]
            out["turnover"] = out["close_price"] * out["volume"]
            out["change_pct"] = df["change_pct"] if "change_pct" in df.columns else 0.0
            out["amplitude"] = 0.0
            out["stock_code"] = stock_code
            return out
    except Exception:
        pass

    # 2. 网络兜底（东方财富 API）
    # 转换股票代码
    if stock_code.startswith("SH"):
        secid = "1." + stock_code[2:]
    elif stock_code.startswith("SZ"):
        secid = "0." + stock_code[2:]
    else:
        return None

    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",  # 日K
        "fqt": "1",    # 前复权
        "beg": start_date,
        "end": end_date,
        "ut": "fa5fd1943c7b386f172d6893dbfba10b",
    }

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    try:
        # 东财境内源：显式禁代理，防环境 HTTP(S)_PROXY 回退（REQ-033 同类坑）
        resp = requests.get(url, params=params, headers=headers, timeout=15,
                            proxies={"http": None, "https": None})
        data = resp.json()

        if not data.get("data") or not data["data"].get("klines"):
            return None

        rows = []
        for line in data["data"]["klines"]:
            parts = line.split(",")
            rows.append({
                "trade_date": parts[0],
                "open_price": float(parts[1]),
                "close_price": float(parts[2]),
                "high_price": float(parts[3]),
                "low_price": float(parts[4]),
                "volume": int(float(parts[5])),
                "turnover": float(parts[6]),
                "change_pct": float(parts[8]) if parts[8] != "-" else 0,
                "amplitude": float(parts[7]) if parts[7] != "-" else 0,
            })

        df = pd.DataFrame(rows)
        df["stock_code"] = stock_code
        return df

    except Exception as e:
        print(f"  [ERROR] {stock_code}: {e}")
        return None


def fetch_all_stocks():
    """从 MySQL 获取所有股票代码并抓取历史数据"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("SELECT stock_code, company_name FROM companies")
    companies = cursor.fetchall()
    conn.close()

    all_data = []
    for code, name in companies:
        print(f"  抓取 {code}...")
        df = fetch_eastmoney_kline(code, start_date="20210101")
        if df is not None and len(df) > 0:
            all_data.append(df)
            print(f"    OK: {len(df)} 条 ({df['trade_date'].iloc[0]} ~ {df['trade_date'].iloc[-1]})")
        else:
            print(f"    SKIP (no data)")
        time.sleep(0.3)  # 避免频率限制

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        return combined
    return pd.DataFrame()


# ===== 数据存储 =====

def save_to_database(df, table="stock_prices_historical"):
    """将历史数据存入 MySQL"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    # 创建历史数据表
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            stock_code VARCHAR(20),
            trade_date DATE,
            open_price DECIMAL(10,4),
            close_price DECIMAL(10,4),
            high_price DECIMAL(10,4),
            low_price DECIMAL(10,4),
            volume BIGINT,
            turnover DECIMAL(18,4),
            change_pct DECIMAL(8,4),
            amplitude DECIMAL(8,4),
            UNIQUE KEY uk_code_date (stock_code, trade_date)
        )
    """)

    inserted = 0
    _failed = 0
    for _, row in df.iterrows():
        try:
            cursor.execute(f"""
                INSERT INTO {table} (stock_code, trade_date, open_price, close_price,
                    high_price, low_price, volume, turnover, change_pct, amplitude)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    close_price=VALUES(close_price), volume=VALUES(volume),
                    change_pct=VALUES(change_pct)
            """, (row["stock_code"], row["trade_date"], row["open_price"],
                  row["close_price"], row["high_price"], row["low_price"],
                  row["volume"], row["turnover"], row["change_pct"], row["amplitude"]))
            if cursor.rowcount > 0:
                inserted += 1
        except Exception as e:
            _failed += 1
            if _failed <= 3:
                print(f"[data] 行插入失败跳过: {type(e).__name__}: {e}")

    if _failed:
        print(f"[data] 共 {_failed} 行插入失败被跳过（table={table}）")
    conn.commit()
    cursor.close()
    conn.close()
    return inserted


def load_from_database():
    """从 MySQL 加载历史数据"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    df = pd.read_sql("""
        SELECT stock_code, trade_date, open_price, close_price,
               high_price, low_price, volume, turnover, change_pct, amplitude
        FROM stock_prices_historical
        ORDER BY stock_code, trade_date
    """, conn)
    conn.close()

    for col in ["open_price", "close_price", "high_price", "low_price", "volume",
                "turnover", "change_pct", "amplitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("  数据抓取模块测试")
    print("=" * 60)

    # 测试抓取
    df = fetch_eastmoney_kline("SH600519", start_date="20210101")
    if df is not None:
        print(f"贵州茅台: {len(df)} 条")
        print(df.head())
    else:
        print("抓取失败")
