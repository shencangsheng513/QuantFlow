"""风险旗标：WVF 绿柱首日 + MACD 柱翻绿。

只做当日风险提示，不生成买卖建议；不参与训练、不写数据库。
口径与研究脚本 research/indicator_lab.py 一致。研究用新浪等比前复权，
流水线读 stock_prices_historical（东财前复权）：方向可比，数值会有小差异。
"""
import sys

import numpy as np
import pandas as pd

WVF_LOOKBACK = 22
WVF_BB = 20
WVF_MULT = 2.0
WVF_HIGH_WINDOW = 50
WVF_HIGH_PCT = 0.85

REQUIRED_COLUMNS = ("stock_code", "trade_date", "close_price", "high_price", "low_price")

FLAG_WVF_ONSET = "WVF_GREEN_ONSET"
FLAG_MACD_HIST_DN = "MACD_HIST_DN"

_FLAG_COLUMNS = {
    "wvf": "float64",
    "wvf_green": "bool",
    "wvf_onset": "bool",
    "macd_hist": "float64",
    "macd_hist_dn": "bool",
    "macd_hist_up": "bool",
}


def _require_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("缺少列: " + ", ".join(missing))


def _flags_for_stock(x):
    close = x["close_price"].astype(float)
    low = x["low_price"].astype(float)

    hcp = close.rolling(WVF_LOOKBACK, min_periods=WVF_LOOKBACK).max()
    wvf = (hcp - low) / hcp.replace(0, np.nan) * 100.0
    mid = wvf.rolling(WVF_BB, min_periods=WVF_BB).mean()
    sd = wvf.rolling(WVF_BB, min_periods=WVF_BB).std(ddof=0)
    range_high = wvf.rolling(WVF_HIGH_WINDOW, min_periods=WVF_HIGH_WINDOW).max() * WVF_HIGH_PCT
    green = (wvf >= mid + WVF_MULT * sd) | (wvf >= range_high)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = dif - dea

    x["wvf"] = wvf
    x["wvf_green"] = green.fillna(False).astype(bool)
    x["wvf_onset"] = (green & ~green.shift(1, fill_value=False)).fillna(False).astype(bool)
    x["macd_hist"] = hist
    x["macd_hist_dn"] = ((hist < 0) & (hist.shift(1) >= 0)).fillna(False).astype(bool)
    x["macd_hist_up"] = ((hist > 0) & (hist.shift(1) <= 0)).fillna(False).astype(bool)
    return x


def compute_indicator_flags(df):
    """按股票计算 WVF / MACD 旗标，返回原始 5 列 + 6 个旗标列。

    行序恢复为输入顺序，便于与调用方逐行对齐。
    """
    _require_columns(df)
    work = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    work["_order"] = np.arange(len(work))

    if work.empty:
        empty = work.drop(columns="_order")
        for col, dtype in _FLAG_COLUMNS.items():
            empty[col] = pd.Series(dtype=dtype)
        return empty.reset_index(drop=True)

    work = work.sort_values(["stock_code", "trade_date"], kind="mergesort")
    parts = [_flags_for_stock(x) for _, x in work.groupby("stock_code", sort=False)]
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def build_risk_snapshot(panel):
    """取每只股票最新一行，给出当日风险旗标快照。

    缺列或空输入直接抛错，不返回空快照冒充成功。
    """
    flags = compute_indicator_flags(panel)
    if flags.empty:
        raise ValueError("输入为空，无法生成风险快照")

    last = (flags.sort_values(["stock_code", "trade_date"], kind="mergesort")
            .groupby("stock_code", sort=False).tail(1))

    as_of = pd.to_datetime(last["trade_date"]).max()
    if pd.isna(as_of):
        raise ValueError("trade_date 无法解析为日期")

    by_code = {}
    for row in last.itertuples(index=False):
        codes = []
        if bool(row.wvf_onset):
            codes.append(FLAG_WVF_ONSET)
        if bool(row.macd_hist_dn):
            codes.append(FLAG_MACD_HIST_DN)
        by_code[str(row.stock_code)] = {
            "wvf": None if pd.isna(row.wvf) else round(float(row.wvf), 4),
            "wvf_green": bool(row.wvf_green),
            "wvf_onset": bool(row.wvf_onset),
            "macd_hist": None if pd.isna(row.macd_hist) else round(float(row.macd_hist), 6),
            "macd_hist_dn": bool(row.macd_hist_dn),
            "macd_hist_up": bool(row.macd_hist_up),
            "flags": codes,
        }

    n_stocks = len(last)
    return {
        "as_of": as_of.strftime("%Y-%m-%d"),
        "n_stocks": n_stocks,
        "n_wvf_green": int(last["wvf_green"].sum()),
        "n_wvf_onset": int(last["wvf_onset"].sum()),
        "n_macd_hist_dn": int(last["macd_hist_dn"].sum()),
        "n_onset_and_hist_dn": int((last["wvf_onset"] & last["macd_hist_dn"]).sum()),
        "n_no_wvf": int(last["wvf"].isna().sum()),
        "by_code": by_code,
    }


def build_risk_list(snapshot):
    """把快照里"今天带旗标"的股票抽成小名单，供日志与看板直接展示。

    只收 flags 非空的行（WVF 首绿 / MACD 柱翻绿）；不带旗标的股票不进日志。
    顺序固定按代码，便于测试与跨日对比；空名单返回空列表，不返回 None
    （None 留给"旧日志没有这个字段"）。
    """
    by_code = snapshot.get("by_code") or {}
    rows = []
    for code, info in by_code.items():
        flags = list(info.get("flags") or [])
        if not flags:
            continue
        rows.append({
            "stock_code": code,
            "flags": flags,
            "wvf": info.get("wvf"),
            "wvf_onset": bool(info.get("wvf_onset")),
            "macd_hist": info.get("macd_hist"),
            "macd_hist_dn": bool(info.get("macd_hist_dn")),
        })
    rows.sort(key=lambda r: r["stock_code"])
    return rows


def _frame(dates, closes, lows):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "stock_code": "SH600000",
        "trade_date": dates,
        "close_price": closes,
        "high_price": closes * 1.005,
        "low_price": np.asarray(lows, dtype=float),
    })


def _selftest():
    n = 80
    dates = pd.bdate_range("2024-01-01", periods=n)

    # 先急跌、再强反弹（WVF 快速回落），末日盘中插针 -> 末日应为首绿
    closes = [100.0] * 60
    for _ in range(5):
        closes.append(closes[-1] * 0.97)
    for _ in range(15):
        closes.append(closes[-1] * 1.03)
    closes = np.asarray(closes[:n], dtype=float)
    lows = closes * 0.99
    lows[60:65] = closes[60:65] * 0.95
    lows[-1] = closes[-1] * 0.80
    wvf_frame = _frame(dates, closes, lows)

    wvf_flags = compute_indicator_flags(wvf_frame)
    last = wvf_flags.iloc[-1]
    assert bool(last["wvf_green"]) and bool(last["wvf_onset"]), "末日插针未产生 WVF 首绿"
    assert int(wvf_flags["wvf_onset"].sum()) >= 1
    assert not bool(wvf_flags.iloc[-2]["wvf_green"]), "插针前一日不应为绿柱"
    assert (wvf_flags["wvf_onset"] <= wvf_flags["wvf_green"]).all(), "首绿必须落在绿柱日内"

    # 涨转跌 -> MACD 柱恰有一次由正翻负
    closes = [100.0 * (1.01 ** i) for i in range(45)]
    closes += [closes[-1] * (0.99 ** i) for i in range(1, 31)]
    macd_frame = _frame(pd.bdate_range("2024-01-01", periods=len(closes)),
                        closes, np.asarray(closes) * 0.99)
    macd_flags = compute_indicator_flags(macd_frame)
    assert int(macd_flags["macd_hist_dn"].sum()) == 1, "涨转跌应恰有一次柱翻绿"
    assert bool(macd_flags.iloc[-1]["macd_hist"] < 0)

    panel = pd.concat([wvf_frame, macd_frame.assign(stock_code="SZ000001")],
                      ignore_index=True)
    snap = build_risk_snapshot(panel)
    assert snap["n_stocks"] == 2
    assert snap["n_wvf_onset"] == int(wvf_flags.iloc[-1]["wvf_onset"]) + int(
        macd_flags.iloc[-1]["wvf_onset"])
    assert snap["n_macd_hist_dn"] == int(
        wvf_flags.iloc[-1]["macd_hist_dn"]) + int(macd_flags.iloc[-1]["macd_hist_dn"])
    assert len(snap["by_code"]) == 2
    assert all(set(v["flags"]) <= {FLAG_WVF_ONSET, FLAG_MACD_HIST_DN}
               for v in snap["by_code"].values())

    print(f"[SELFTEST] PASS as_of={snap['as_of']} n_stocks={snap['n_stocks']} "
          f"wvf_onset={snap['n_wvf_onset']} macd_hist_dn={snap['n_macd_hist_dn']}")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print("用法: python src/risk_flags.py --selftest")
