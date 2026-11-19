"""用 AKShare 扩展数据集 - 获取 100+ 只真实 A 股"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import akshare as ak
import pandas as pd
import pymysql
import time
from datetime import datetime
from config import MYSQL_CONFIG


# 沪深300成分股（优质大盘股）
HS300_STOCKS = [
    "SH600519", "SH601318", "SH600036", "SZ000858", "SH600276",
    "SH601166", "SZ000333", "SH600900", "SZ002304", "SZ002415",
    "SH601888", "SZ000568", "SZ000001", "SH600031", "SZ000725",
    "SH601012", "SZ002714", "SH601899", "SH600809", "SZ002352",
    "SH600309", "SH601668", "SZ000651", "SH600048", "SZ002475",
    "SH601601", "SZ000538", "SH600585", "SH601398", "SH601288",
    "SH600016", "SH601138", "SZ002027", "SH601628", "SH600000",
    "SZ000661", "SZ002142", "SH601211", "SH600050", "SZ002049",
    "SH601669", "SZ000776", "SH601818", "SZ000002", "SH601688",
    "SH600030", "SZ002371", "SH601633", "SZ000338", "SH601985",
]

# 中证500部分成分股（中盘成长股）
ZZ500_STOCKS = [
    "SZ002050", "SZ002028", "SZ002032", "SZ002241", "SZ002340",
    "SZ002410", "SZ002460", "SZ002466", "SZ002475", "SZ002493",
    "SH600570", "SH600571", "SH600588", "SH600845", "SH600848",
    "SH603259", "SH603288", "SH603501", "SH603799", "SH603833",
    "SZ002008", "SZ002013", "SZ002050", "SZ002120", "SZ002138",
    "SZ002179", "SZ002230", "SZ002236", "SZ002241", "SZ002273",
    "SZ300014", "SZ300033", "SZ300059", "SZ300122", "SZ300124",
    "SZ300142", "SZ300223", "SZ300347", "SZ300408", "SZ300413",
    "SZ300433", "SZ300454", "SZ300496", "SZ300529", "SZ300568",
    "SZ300601", "SZ300628", "SZ300661", "SZ300750", "SZ300760",
]


def akshare_to_standard(code):
    """将 AKShare 格式转为标准格式"""
    if code.startswith("6"):
        return f"SH{code}"
    else:
        return f"SZ{code}"


def fetch_akshare_history(stock_code, start_date="20210101"):
    """用 shared.data_source 或 AKShare 获取单只股票历史数据"""
    try:
        from shared.data_source import get_kline_df
        df = get_kline_df(stock_code, start_date=start_date)
        if df is not None and len(df) > 0:
            df = df.copy()
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
            cols = ["stock_code", "trade_date", "open_price", "close_price",
                    "high_price", "low_price", "volume", "turnover",
                    "change_pct", "amplitude"]
            return df[[c for c in cols if c in df.columns]]
    except Exception as e:
        pass

    # 转换代码格式
    if stock_code.startswith("SH"):
        ak_code = stock_code[2:]
    elif stock_code.startswith("SZ"):
        ak_code = stock_code[2:]
    else:
        ak_code = stock_code

    try:
        df = ak.stock_zh_a_hist(
            symbol=ak_code,
            period="daily",
            start_date=start_date,
            end_date=datetime.now().strftime("%Y%m%d"),
            adjust="qfq",  # 前复权
        )

        if df is None or len(df) == 0:
            return None

        # 统一列名
        df = df.rename(columns={
            "日期": "trade_date",
            "开盘": "open_price",
            "收盘": "close_price",
            "最高": "high_price",
            "最低": "low_price",
            "成交量": "volume",
            "成交额": "turnover",
            "涨跌幅": "change_pct",
            "振幅": "amplitude",
        })

        df["stock_code"] = stock_code
        df["trade_date"] = pd.to_datetime(df["trade_date"])

        # 只保留需要的列
        cols = ["stock_code", "trade_date", "open_price", "close_price",
                "high_price", "low_price", "volume", "turnover",
                "change_pct", "amplitude"]
        df = df[[c for c in cols if c in df.columns]]

        return df

    except Exception as e:
        print(f"  [ERROR] {stock_code}: {e}")
        return None


def save_to_db(df, table="stock_prices_historical"):
    """保存到数据库"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    # 确保表存在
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


def expand_dataset():
    """扩展数据集到 100+ 只股票"""
    all_stocks = list(set(HS300_STOCKS + ZZ500_STOCKS))
    print(f"目标股票数: {len(all_stocks)}")

    # 检查数据库已有哪些
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT stock_code FROM stock_prices_historical")
    existing = {row[0] for row in cursor.fetchall()}
    conn.close()
    print(f"数据库已有: {len(existing)} 只")

    # 过滤出需要新增的
    new_stocks = [s for s in all_stocks if s not in existing]
    print(f"需要新增: {len(new_stocks)} 只")

    if len(new_stocks) == 0:
        print("数据已齐全，无需扩展")
        return

    success = 0
    fail = 0
    for i, code in enumerate(new_stocks):
        print(f"  [{i+1}/{len(new_stocks)}] 抓取 {code}...", end=" ")
        df = fetch_akshare_history(code)
        if df is not None and len(df) > 100:
            n = save_to_db(df)
            print(f"OK: {len(df)} 条")
            success += 1
        else:
            print("SKIP")
            fail += 1
        time.sleep(0.5)  # 避免频率限制

    print(f"\n完成! 成功: {success}, 跳过: {fail}")

    # 统计
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_prices_historical")
    total_stocks = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM stock_prices_historical")
    total_rows = cursor.fetchone()[0]
    conn.close()
    print(f"数据库总计: {total_stocks} 只股票, {total_rows} 条记录")


if __name__ == "__main__":
    expand_dataset()
