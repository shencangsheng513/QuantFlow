"""用新浪 API 扩展数据集 - 这个 API 之前验证过可用"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import pandas as pd
import numpy as np
import pymysql
import time
from datetime import datetime, timedelta
from config import MYSQL_CONFIG


# 更多真实 A 股代码
EXTRA_STOCKS = [
    # 沪市
    "sh600519", "sh601318", "sh600036", "sh600276", "sh601166",
    "sh600900", "sh601888", "sh600031", "sh601012", "sh600809",
    "sh601899", "sh600309", "sh601668", "sh600048", "sh601601",
    "sh600585", "sh601398", "sh601288", "sh600016", "sh601138",
    "sh601628", "sh600000", "sh601211", "sh600050", "sh601669",
    "sh601818", "sh600030", "sh601633", "sh601985", "sh600570",
    "sh600571", "sh600588", "sh600845", "sh600848", "sh603259",
    "sh603288", "sh603501", "sh603799", "sh603833", "sh600809",
    # 深市
    "sz000858", "sz000333", "sz002304", "sz002415", "sz000568",
    "sz000001", "sz000725", "sz002714", "sz002352", "sz000651",
    "sz000538", "sz002027", "sz000661", "sz002142", "sz002049",
    "sz000776", "sz000338", "sz002050", "sz002028", "sz002032",
    "sz002241", "sz002340", "sz002410", "sz002460", "sz002466",
    "sz002008", "sz002013", "sz002120", "sz002138", "sz002179",
    "sz002230", "sz002236", "sz002273", "sz300014", "sz300033",
    "sz300059", "sz300122", "sz300124", "sz300142", "sz300223",
    "sz300347", "sz300408", "sz300413", "sz300433", "sz300454",
    "sz300496", "sz300529", "sz300568", "sz300601", "sz300628",
    "sz300661", "sz300750", "sz300760",
]


def fetch_sina_kline(stock_code, start_date="2021-01-01"):
    """用新浪财经 API 获取历史日K线"""
    url = f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    params = {
        "symbol": stock_code,
        "scale": "240",  # 日K
        "ma": "no",
        "datalen": "2000",  # 获取足够多的数据
    }
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    try:
        # 新浪境内源：显式禁代理，防环境 HTTP(S)_PROXY 回退（REQ-033 同类坑）
        resp = requests.get(url, params=params, headers=headers, timeout=15,
                            proxies={"http": None, "https": None})
        data = resp.json()

        if not data:
            return None

        rows = []
        for item in data:
            trade_date = item.get("day", "")
            if trade_date < start_date:
                continue
            rows.append({
                "trade_date": trade_date,
                "open_price": float(item.get("open", 0)),
                "close_price": float(item.get("close", 0)),
                "high_price": float(item.get("high", 0)),
                "low_price": float(item.get("low", 0)),
                "volume": int(float(item.get("volume", 0))),
                "turnover": 0,
                "change_pct": 0,
                "amplitude": 0,
            })

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["stock_code"] = stock_code.upper()
        df["trade_date"] = pd.to_datetime(df["trade_date"])

        # 计算涨跌幅
        df = df.sort_values("trade_date").reset_index(drop=True)
        df["change_pct"] = df["close_price"].pct_change() * 100
        df["amplitude"] = ((df["high_price"] - df["low_price"]) / df["close_price"].shift(1) * 100).fillna(0)

        return df

    except Exception as e:
        print(f"  [ERROR] {stock_code}: {e}")
        return None


def save_to_db(df, table="stock_prices_historical"):
    """保存到数据库"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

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
                  row["volume"], row.get("turnover", 0), row.get("change_pct", 0),
                  row.get("amplitude", 0)))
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


def expand():
    """扩展数据集"""
    # 检查已有
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT stock_code FROM stock_prices_historical")
    existing = {row[0] for row in cursor.fetchall()}
    conn.close()
    print(f"数据库已有: {len(existing)} 只")

    # 过滤需要新增的
    new_stocks = [s for s in EXTRA_STOCKS if s.upper() not in existing]
    print(f"需要新增: {len(new_stocks)} 只")

    if not new_stocks:
        print("数据已齐全")
        return

    success = 0
    for i, code in enumerate(new_stocks):
        print(f"  [{i+1}/{len(new_stocks)}] {code}...", end=" ")
        df = fetch_sina_kline(code)
        if df is not None and len(df) > 100:
            n = save_to_db(df)
            print(f"OK ({len(df)} 条)")
            success += 1
        else:
            print("SKIP")
        time.sleep(0.3)

    # 统计
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_prices_historical")
    total_stocks = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM stock_prices_historical")
    total_rows = cursor.fetchone()[0]
    conn.close()
    print(f"\n总计: {total_stocks} 只股票, {total_rows} 条记录")


if __name__ == "__main__":
    expand()
