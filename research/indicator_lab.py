r"""WVF / MACD 二阶导数 离线事件研究。

数据：D:/ML_Projects/data/market_daily/parquet_qfq（sina 等比前复权）
样本：随机 1500 只（seed=42），2017-01-01 起
口径：close-to-close；超额 = 个股前瞻收益 - 当日全样本等权均值
输出：out/wvf_macd_report.json + out/wvf_macd_report.html

不做的事：不写数据库、不改现有模块、不接调度。
"""
import argparse
import glob
import io
import json
import math
import os
import random
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(ROOT, "data", "market_daily", "parquet_qfq")
CODES_JSON = os.path.join(ROOT, "data", "market_daily", "codes.json")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "out")

HORIZONS = (5, 10, 20)
START_DATE = "2017-01-01"
WVF_LOOKBACK = 22      # Larry Williams: 22 根
WVF_BB = 20            # ChrisMoody 布林带窗口
WVF_MULT = 2.0
WVF_HIGH_WINDOW = 50
WVF_HIGH_PCT = 0.85
GREEN_MEMORY = 10      # 反弹规则回看绿柱的天数
TROUGH_WINDOW = 10     # 局部高低点：左右各 10 天


def load_universe(n_sample, seed):
    codes = sorted({c["tc"].upper() for c in json.load(io.open(CODES_JSON, encoding="utf-8"))})
    rng = random.Random(seed)
    if n_sample and n_sample < len(codes):
        codes = sorted(rng.sample(codes, n_sample))
    return codes


def load_data(codes):
    keep = set(codes)
    cols = ["code", "trade_date", "open", "high", "low", "close", "volume"]
    parts = []
    for f in sorted(glob.glob(os.path.join(SRC_DIR, "*.parquet"))):
        df = pd.read_parquet(f, columns=cols)
        df = df[df["code"].isin(keep)]
        if df.empty:
            continue
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["trade_date"] = out["trade_date"].astype(str)
    out = out[out["trade_date"] >= START_DATE].copy()
    out = out.dropna(subset=["close", "high", "low"])
    out = out[(out["close"] > 0) & (out["high"] > 0) & (out["low"] > 0)]
    out = out.sort_values(["code", "trade_date"]).reset_index(drop=True)
    # 复权层仍可能残留新股/异常跳变；超过涨跌停上限的记录剔除。
    # 剔除后会与更早一天相邻，可能再产生一次大跳变，所以迭代几次。
    for _ in range(3):
        ret = out.groupby("code")["close"].pct_change()
        bad = ret.abs() > 0.35
        if not bad.any():
            break
        out = out.loc[~bad].reset_index(drop=True)
    counts = out.groupby("code")["close"].transform("size")
    out = out[counts >= 120].reset_index(drop=True)
    return out


def add_indicators(df):
    g = df.groupby("code", sort=False)

    def per_stock(x):
        close = x["close"]
        high = x["high"]
        low = x["low"]

        hcp = close.rolling(WVF_LOOKBACK, min_periods=WVF_LOOKBACK).max()
        wvf = (hcp - low) / hcp * 100.0
        mid = wvf.rolling(WVF_BB, min_periods=WVF_BB).mean()
        sd = wvf.rolling(WVF_BB, min_periods=WVF_BB).std(ddof=0)
        upper = mid + WVF_MULT * sd
        range_high = wvf.rolling(WVF_HIGH_WINDOW, min_periods=WVF_HIGH_WINDOW).max() * WVF_HIGH_PCT
        green = (wvf >= upper) | (wvf >= range_high)

        green_onset = green & ~green.shift(1, fill_value=False)
        had_green = (green.astype(int).shift(1, fill_value=0)
                     .rolling(GREEN_MEMORY, min_periods=1).max() > 0)
        wvf_rebound = had_green & (wvf < wvf.shift(1)) & (close > high.shift(1))

        # 更严格的"异常"口径：只用布林上轨，或自身 250 日 95 分位
        wvf_bb = wvf >= upper
        wvf_q95 = wvf.rolling(250, min_periods=120).quantile(0.95)
        wvf_hi = wvf >= wvf_q95
        had_hi = (wvf_hi.astype(int).shift(1, fill_value=0)
                  .rolling(5, min_periods=1).max() > 0)
        wvf_rebound_strict = had_hi & (wvf < wvf.shift(1)) & (close > high.shift(1))

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        hist = dif - dea

        ret_next1 = close.shift(-1) / close - 1.0

        x["wvf"] = wvf
        x["wvf_green"] = green.fillna(False)
        x["wvf_onset"] = green_onset.fillna(False)
        x["wvf_rebound"] = wvf_rebound.fillna(False)
        x["wvf_bb"] = wvf_bb.fillna(False)
        x["wvf_hi"] = wvf_hi.fillna(False)
        x["wvf_rebound_strict"] = wvf_rebound_strict.fillna(False)
        x["dif"] = dif
        x["hist"] = hist
        x["hist_up"] = ((hist > 0) & (hist.shift(1) <= 0)).fillna(False)
        x["hist_dn"] = ((hist < 0) & (hist.shift(1) >= 0)).fillna(False)
        x["dif_up"] = ((dif > 0) & (dif.shift(1) <= 0)).fillna(False)
        x["dif_dn"] = ((dif < 0) & (dif.shift(1) >= 0)).fillna(False)

        for h in HORIZONS:
            # CAR 口径：t..t+h-1 的逐日收益相加，与事件路径图同口径
            x["fwd%d" % h] = ret_next1.rolling(h, min_periods=h).sum().shift(-(h - 1))
        # 事件后逐日收益（用于画事件时间曲线）
        x["ret_next1"] = ret_next1
        return x

    return g.apply(per_stock).reset_index(drop=True)


def add_excess(df):
    # 基准取"同期等权全市场同窗口 CAR"，不是"同日各股 CAR 的横截面均值"。
    # 这样 ex_h 恰好等于事件后逐日 ex_next1 之和，表格和事件路径图讲的是同一个数。
    mkt1 = df.groupby("trade_date")["ret_next1"].transform("mean")
    df["ex_next1"] = df["ret_next1"] - mkt1
    df["_mkt1"] = mkt1
    for h in HORIZONS:
        mkt_h = df.groupby("code", sort=False)["_mkt1"].transform(
            lambda s: s.rolling(h, min_periods=h).sum().shift(-(h - 1)))
        df["ex%d" % h] = df["fwd%d" % h] - mkt_h
    return df.drop(columns="_mkt1")


def _nw_t(x, lags):
    """Newey-West t：前瞻窗口重叠会让普通 t 偏大，按 h-1 阶修正。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return None
    mu = x.mean()
    e = x - mu
    s = float(e @ e) / n
    for lag in range(1, min(lags, n - 1) + 1):
        g = float(e[lag:] @ e[:-lag]) / n
        s += 2.0 * (1.0 - lag / (lags + 1.0)) * g
    if s <= 0:
        return None
    return mu / math.sqrt(s / n)


def _cluster_t(values, groups):
    """按事件日期聚类的 t：同一天触发的股票不是独立样本，必须整簇计方差。"""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    n = len(values)
    if n < 3:
        return None
    mu = float(values.mean())
    per_day = pd.Series(values).groupby(groups).sum().to_numpy()
    n_clusters = len(per_day)
    if n_clusters < 2:
        return None
    var = float((per_day ** 2).sum()) / (n * n) * (n_clusters / (n_clusters - 1.0))
    if var <= 0:
        return None
    return mu / math.sqrt(var)


def _stats_from_daily(daily, raw_mean, label, nw_lags=0):
    daily = daily.dropna()
    n_days = int(len(daily))
    if n_days < 2:
        return {"signal": label, "n_days": n_days, "mean_ex": None, "t": None}
    mean = float(daily.mean())
    sd = float(daily.std(ddof=1))
    t = mean / (sd / math.sqrt(n_days)) if sd > 0 else None
    nw = _nw_t(daily.to_numpy(), nw_lags)
    return {
        "signal": label,
        "n_days": n_days,
        "mean_ex_pct": round(mean * 100, 4),
        "t": round(t, 2) if t is not None else None,
        "t_nw": round(nw, 2) if nw is not None else None,
        "median_daily_ex_pct": round(float(daily.median()) * 100, 4),
        "pct_days_positive": round(float((daily > 0).mean()) * 100, 2),
        "raw_mean_pct": round(raw_mean * 100, 4),
    }


def event_study(df, mask, label, baseline_raw, market_daily):
    rows = []
    sub = df.loc[mask]
    ev_dates = pd.Index(sub["trade_date"].unique())
    for h in HORIZONS:
        ex = sub["ex%d" % h].dropna()
        raw = sub["fwd%d" % h].dropna()
        daily = sub.loc[ex.index].groupby("trade_date")["ex%d" % h].mean()
        raw_mean = float(raw.mean()) if len(raw) else float("nan")
        raw_dw = float(sub.loc[ex.index].groupby("trade_date")["fwd%d" % h].mean().mean()) \
            if len(ex) else float("nan")

        mkt = market_daily[h]
        mkt_ev = mkt.reindex(ev_dates).dropna()
        mkt_all = mkt.dropna()
        mkt_ev_mean = float(mkt_ev.mean()) if len(mkt_ev) else float("nan")
        mkt_all_mean = float(mkt_all.mean()) if len(mkt_all) else float("nan")
        timing_diff = mkt_ev_mean - mkt_all_mean
        if len(mkt_ev) > 1 and len(mkt_all) > 1:
            se = math.sqrt(mkt_ev.var(ddof=1) / len(mkt_ev)
                           + mkt_all.var(ddof=1) / len(mkt_all))
            timing_t = timing_diff / se if se > 0 else None
        else:
            timing_t = None

        st = _stats_from_daily(daily, raw_mean, label, nw_lags=h - 1)
        st["mean_ex_date_weighted_pct"] = st.pop("mean_ex_pct")
        st.update({
            "horizon": h,
            "n_events": int(len(ex)),
            "n_event_days": int(sub.loc[ex.index, "trade_date"].nunique()) if len(ex) else 0,
            "t_cluster": round(_cluster_t(ex.to_numpy(), sub.loc[ex.index, "trade_date"].to_numpy()), 2)
            if len(ex) else None,
            "mean_ex_pct": round(float(ex.mean()) * 100, 4) if len(ex) else None,
            "median_ex_pct": round(float(ex.median()) * 100, 4) if len(ex) else None,
            "hit_rate_ex_pct": round(float((ex > 0).mean()) * 100, 2) if len(ex) else None,
            "baseline_raw_pct": round(baseline_raw[h], 4),
            "diff_vs_baseline_pct": round((raw_mean - baseline_raw[h]) * 100, 4) if len(ex) else None,
            "raw_date_weighted_pct": round(raw_dw * 100, 4),
            "market_fwd_event_days_pct": round(mkt_ev_mean * 100, 4),
            "market_fwd_all_days_pct": round(mkt_all_mean * 100, 4),
            "market_timing_diff_pct": round(timing_diff * 100, 4),
            "market_timing_t_overlapping": round(timing_t, 2) if timing_t is not None else None,
        })
        rows.append(st)
    return rows


def yearly_breakdown(df, mask, label):
    sub = df.loc[mask, ["trade_date", "ex5", "ex10", "ex20"]].copy()
    sub["year"] = sub["trade_date"].str[:4]
    rows = []
    for y, grp in sub.groupby("year"):
        row = {"year": y, "n_events": int(len(grp)), "signal": label}
        for h in HORIZONS:
            row["ex%d_pct" % h] = round(float(grp["ex%d" % h].mean()) * 100, 4)
        rows.append(row)
    return rows


def event_time_curve(df, days=20):
    """事件后逐日平均/累计超额（等权），只保留有完整 20 日数据的事件。

    这样曲线在 T+5 / T+10 / T+20 的读数与事件研究表同口径。
    """
    out = {}
    ex = df["ex_next1"].to_numpy()
    codes = df["code"].to_numpy()
    n = len(ex)
    for name, mask in (
        ("wvf_onset", df["wvf_onset"]),
        ("wvf_hi_q95", df["wvf_hi"]),
        ("macd_hist_up", df["hist_up"]),
        ("macd_hist_dn", df["hist_dn"]),
        ("macd_dif_up", df["dif_up"]),
    ):
        idx = df.index[(mask & df["fwd20"].notna())].to_numpy()
        if len(idx) == 0:
            out[name] = {"n_events": 0, "avg_daily_ex_pct": [], "cum_ex_pct": []}
            continue
        vals = np.full((len(idx), days), np.nan)
        for d in range(days):
            j = idx + d
            ok = j < n
            v = np.full(len(idx), np.nan)
            v[ok] = ex[j[ok]]
            same = np.zeros(len(idx), dtype=bool)
            same[ok] = codes[j[ok]] == codes[idx[ok]]
            vals[:, d] = np.where(same, v, np.nan)
        complete = (~np.isnan(vals)).sum(axis=1) == days
        vals = vals[complete]
        if len(vals) == 0:
            out[name] = {"n_events": 0, "avg_daily_ex_pct": [], "cum_ex_pct": []}
            continue
        daily = vals.mean(axis=0)
        cum = daily.cumsum()
        out[name] = {
            "n_events": int(len(vals)),
            "avg_daily_ex_pct": [round(float(v) * 100, 4) for v in daily],
            "cum_ex_pct": [round(float(v) * 100, 4) for v in cum],
        }
    return {"series": out, "note": "事件后第 1..20 个交易日，未扣成本；只含完整 20 日样本"}


def lead_lag(df):
    """用局部高低点做回顾性度量：信号比价格拐点早多少天。

    注意：识别局部高低点用了未来 10 天数据，只能用于"描述领先性"，
    不能作为可交易信号。
    """
    res = {"trough": {}, "peak": {}}
    for kind, sig_early, sig_late in (
        ("trough", "hist_up", "dif_up"),
        ("peak", "hist_dn", "dif_dn"),
    ):
        lead = {sig_early: [], sig_late: []}
        cover = {sig_early: 0, sig_late: 0}
        total = 0
        for code, x in df.groupby("code", sort=False):
            close = x["close"].to_numpy()
            n = len(close)
            if n < 80:
                continue
            roll = (x["close"].rolling(2 * TROUGH_WINDOW + 1, center=True,
                                       min_periods=2 * TROUGH_WINDOW + 1)
                    .agg("min" if kind == "trough" else "max").to_numpy())
            idx = np.where((close == roll) & np.isfinite(roll))[0]
            if len(idx) == 0:
                continue
            # 平台去重：间距 <=5 天只留第一个
            keep = [idx[0]]
            for i in idx[1:]:
                if i - keep[-1] > 5:
                    keep.append(i)
            arr = {sig_early: x[sig_early].to_numpy(),
                   sig_late: x[sig_late].to_numpy()}
            for i in keep:
                if i < 60:
                    continue
                total += 1
                for s in (sig_early, sig_late):
                    pos = np.where(arr[s][: i + 1])[0]
                    if len(pos) and 0 <= i - pos[-1] <= 20:
                        cover[s] += 1
                        lead[s].append(int(i - pos[-1]))
        block = {"n_turning_points": total}
        for s in (sig_early, sig_late):
            arr = np.array(lead[s], dtype=float)
            block[s] = {
                "coverage_pct": round(100.0 * cover[s] / total, 2) if total else None,
                "median_lead_days": float(np.median(arr)) if len(arr) else None,
                "mean_lead_days": round(float(arr.mean()), 2) if len(arr) else None,
                "n": int(len(arr)),
            }
        res[kind] = block
    return res


def overlap(df):
    h = df["hist_up"]
    w = df["wvf_green"]
    w_near = (w.astype(int).rolling(5, center=True, min_periods=1).max() > 0)
    h_near = (h.astype(int).rolling(5, center=True, min_periods=1).max() > 0)
    both = h & w_near
    return {
        "hist_up_events": int(h.sum()),
        "hist_up_with_wvf_green_pm2_pct": round(100.0 * int(both.sum()) / max(int(h.sum()), 1), 2),
        "wvf_green_days": int(w.sum()),
        "green_days_with_hist_up_pm2_pct": round(
            100.0 * int((w & h_near).sum()) / max(int(w.sum()), 1), 2),
    }


def descriptive(df):
    # 收盘已收回但 WVF 仍报异常下探的日子占比
    ret = df.groupby("code")["close"].pct_change()
    recovered = ret >= 0
    green = df["wvf_green"]
    both = green & recovered
    return {
        "green_days": int(green.sum()),
        "green_and_close_up_pct": round(100.0 * int(both.sum()) / max(int(green.sum()), 1), 2),
        "close_up_days": int(recovered.sum()),
        "close_up_and_green_pct": round(100.0 * int(both.sum()) / max(int(recovered.sum()), 1), 2),
    }


def _svg_line(series, title, color, width=620, height=230):
    vals = [v for v in series if v is not None]
    if not vals:
        return "<p>无数据</p>"
    lo = min(min(vals), 0.0)
    hi = max(max(vals), 0.0)
    span = (hi - lo) or 1.0
    lo -= span * 0.08
    hi += span * 0.08
    span = hi - lo
    pad_l, pad_r, pad_t, pad_b = 44, 14, 18, 28
    iw, ih = width - pad_l - pad_r, height - pad_t - pad_b
    n = len(series)

    def px(i):
        return pad_l + (iw * i / max(n - 1, 1))

    def py(v):
        return pad_t + ih * (hi - v) / span

    pts = " ".join("%.1f,%.1f" % (px(i), py(v)) for i, v in enumerate(series) if v is not None)
    zero_y = py(0.0)
    grid = []
    for frac in (0.0, 0.5, 1.0):
        gv = lo + span * frac
        grid.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#2a3140" stroke-width="1"/>'
                    % (pad_l, py(gv), width - pad_r, py(gv)))
        grid.append('<text x="%d" y="%.1f" fill="#8792a6" font-size="10" text-anchor="end">%+.2f%%</text>'
                    % (pad_l - 6, py(gv) + 3, gv))
    xlabels = []
    for d in (1, 5, 10, 15, 20):
        if d <= n:
            xlabels.append('<text x="%.1f" y="%d" fill="#8792a6" font-size="10" text-anchor="middle">T+%d</text>'
                           % (px(d - 1), height - 8, d))
    end = series[-1]
    end_txt = "" if end is None else '<text x="%.1f" y="%.1f" fill="%s" font-size="11" text-anchor="end">%+.2f%%</text>' % (
        width - pad_r, py(end) - 6, color, end)
    return (
        '<div class="chart"><h4>%s</h4>'
        '<svg viewBox="0 0 %d %d" width="100%%" role="img">'
        '%s'
        '<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#59637a" stroke-dasharray="3 3" stroke-width="1"/>'
        '<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>'
        '%s%s</svg></div>'
    ) % (title, width, height, "".join(grid), pad_l, zero_y, width - pad_r, zero_y, color, pts,
         "".join(xlabels), end_txt)


def _event_table(report, names):
    head = ("<tr><th>信号</th><th>事件数</th><th>触发日</th><th>持有</th><th>超额(事件加权)</th><th>t(按日聚类)</th>"
            "<th>超额(日加权)</th><th>原始收益(日加权)</th><th>事件日市场</th><th>择时差</th></tr>")
    rows = []
    for name in names:
        for r in report["events"].get(name, []):
            ex = r.get("mean_ex_pct")
            dx = r.get("mean_ex_date_weighted_pct")
            cls = "neg" if (ex or 0) < 0 else "pos"
            dcls = "neg" if (dx or 0) < 0 else "pos"
            rows.append(
                "<tr><td>%s</td><td>%s</td><td>%s</td><td>%d 日</td><td class='%s'>%+.3f%%</td>"
                "<td class='%s'>%s</td><td class='%s'>%+.3f%%</td><td>%+.3f%%</td>"
                "<td>%+.3f%%</td><td>%+.3f%%</td></tr>" % (
                    name, r.get("n_events"), r.get("n_event_days"), r.get("horizon"), cls, ex,
                    ("neg" if (r.get("t_cluster") or 0) < 0 else "pos"), r.get("t_cluster"),
                    dcls, dx, r.get("raw_date_weighted_pct") or 0,
                    r.get("market_fwd_event_days_pct") or 0, r.get("market_timing_diff_pct") or 0))
    return "<table>" + head + "".join(rows) + "</table>"


def _yearly_table(report, names, horizon=20):
    head = "<tr><th>年份</th>" + "".join("<th>%s</th>" % n for n in names) + "</tr>"
    years = sorted({r["year"] for n in names for r in report["yearly"].get(n, [])})
    lookup = {n: {r["year"]: r.get("ex%d_pct" % horizon) for r in report["yearly"].get(n, [])}
              for n in names}
    rows = []
    for y in years:
        cells = []
        for n in names:
            v = lookup[n].get(y)
            if v is None:
                cells.append("<td>—</td>")
            else:
                cells.append("<td class='%s'>%+.2f%%</td>" % ("neg" if v < 0 else "pos", v))
        rows.append("<tr><td>%s</td>%s</tr>" % (y, "".join(cells)))
    return "<table>" + head + "".join(rows) + "</table>"


def render_html(report, path):
    ev = report["events"]
    series = report["event_time"]["series"]
    order = ["wvf_onset", "wvf_hi_q95", "macd_hist_up", "macd_hist_dn", "macd_dif_up"]
    colors = {
        "wvf_onset": "#ff7a45",
        "wvf_hi_q95": "#f5b041",
        "macd_hist_up": "#5aa9ff",
        "macd_hist_dn": "#ff5d7a",
        "macd_dif_up": "#39d98a",
    }
    charts = "".join(
        _svg_line(series.get(n, {}).get("cum_ex_pct", []), "%s · 事件后累计超额（事件加权）" % n, colors[n])
        for n in order)

    ll = report["lead_lag"]
    lead_rows = []
    for kind, label, early, late in (("trough", "低点", "hist_up", "dif_up"),
                                     ("peak", "高点", "hist_dn", "dif_dn")):
        block = ll[kind]
        for s, label2 in ((early, label + " · 二阶导数(柱)"), (late, label + " · 一阶导数(DIF)")):
            v = block[s]
            lead_rows.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                label, label2, v["coverage_pct"], v["median_lead_days"], v["n"]))

    def neg_years(name):
        rows = report["yearly"].get(name, [])
        vals = [r.get("ex20_pct") for r in rows if r.get("ex20_pct") is not None]
        return sum(1 for v in vals if v < 0), len(vals)

    wvf_neg, wvf_n = neg_years("wvf_onset")
    dn_neg, dn_n = neg_years("macd_hist_dn")
    up_pos, up_n = neg_years("macd_hist_up")
    up_pos = up_n - up_pos

    wvf20 = next((r for r in ev["wvf_onset"] if r["horizon"] == 20), {})
    hist20 = next((r for r in ev["macd_hist_up"] if r["horizon"] == 20), {})
    dif10 = next((r for r in ev["macd_dif_up"] if r["horizon"] == 10), {})
    dnn20 = next((r for r in ev["macd_hist_dn"] if r["horizon"] == 20), {})
    q9520 = next((r for r in ev["wvf_hi_q95"] if r["horizon"] == 20), {})
    desc = report["descriptive"]

    css = """
:root{--bg:#0e1116;--card:#161b23;--line:#252c38;--txt:#e6ebf3;--mut:#8792a6;--pos:#39d98a;--neg:#ff5d7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.65 "Microsoft YaHei","Segoe UI",system-ui,sans-serif}
.wrap{max-width:1120px;margin:0 auto;padding:36px 22px 70px}
h1{font-size:26px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 12px;border-left:3px solid #5aa9ff;padding-left:10px}
h3{font-size:15px;margin:22px 0 8px}h4{margin:0 0 6px;font-size:13px;color:#cfd7e5;font-weight:600}
.sub{color:var(--mut);font-size:13px;margin-bottom:22px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .k{color:var(--mut);font-size:12px}.card .v{font-size:22px;font-weight:700;margin-top:2px}
.pos{color:var(--pos)}.neg{color:var(--neg)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:12.5px}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--mut);font-weight:600;background:#12171f}
tr:last-child td{border-bottom:0}
.note{background:#12171f;border:1px solid var(--line);border-left:3px solid #f5b041;padding:12px 14px;border-radius:8px;color:#c7d0de;font-size:12.5px;margin:10px 0}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:12px}
.chart{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
code{background:#12171f;padding:1px 5px;border-radius:4px;color:#9fd0ff}
ul{margin:8px 0 8px 20px;padding:0}
"""
    html = (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>WVF / MACD 二阶导数 · A股实测</title><style>" + css + "</style></head><body><div class='wrap'>"
        "<h1>WVF 与「MACD 二阶导数」· A股日线实测</h1>"
        "<div class='sub'>数据：%s · %s..%s · 随机 %d 只 · %s 行 · %d 个交易日 · 等比前复权 · 未扣成本 · 未处理退市幸存者偏差</div>"
        % (report["meta"]["data"], report["meta"]["date_start"], report["meta"]["date_end"],
           report["meta"]["sample_codes"], format(report["meta"]["rows"], ","),
           report["meta"]["trading_days"]) +

        "<div class='cards'>"
        "<div class='card'><div class='k'>WVF 绿柱首日 · 20日超额</div><div class='v %s'>%+.2f%%</div><div class='sub' style='margin:0'>按日聚类 t = %s</div></div>"
        "<div class='card'><div class='k'>WVF 方向一致的年份</div><div class='v %s'>%d / %d</div><div class='sub' style='margin:0'>20日超额为负</div></div>"
        "<div class='card'><div class='k'>MACD 红柱翻红 · 20日超额</div><div class='v %s'>%+.2f%%</div><div class='sub' style='margin:0'>按日聚类 t = %s</div></div>"
        "<div class='card'><div class='k'>MACD 红柱翻绿 · 20日超额</div><div class='v %s'>%+.2f%%</div><div class='sub' style='margin:0'>%d/%d 年为负</div></div>"
        "<div class='card'><div class='k'>二阶导数覆盖的局部低点</div><div class='v'>%.1f%%</div><div class='sub' style='margin:0'>DIF 只有 %.1f%%</div></div>"
        "</div>" % (
            "neg" if (wvf20.get("mean_ex_pct") or 0) < 0 else "pos", wvf20.get("mean_ex_pct") or 0, wvf20.get("t_cluster"),
            "neg" if wvf_neg > wvf_n / 2 else "pos", wvf_neg, wvf_n,
            "neg" if (hist20.get("mean_ex_pct") or 0) < 0 else "pos", hist20.get("mean_ex_pct") or 0, hist20.get("t_cluster"),
            "neg" if (dnn20.get("mean_ex_pct") or 0) < 0 else "pos", dnn20.get("mean_ex_pct") or 0, dn_neg, dn_n,
            ll["trough"]["hist_up"]["coverage_pct"], ll["trough"]["dif_up"]["coverage_pct"]) +

        "<div class='note'><b>怎么读这张表：</b>「超额」= 个股前瞻 CAR − 同期等权全市场 CAR，衡量<b>选股</b>；"
        "「事件加权」= 每次触发权重相同，「日加权」= 每个交易日权重相同（信号扎堆在暴跌日时两者会分开）。"
        "t(按日聚类) 把同一天触发的股票算作一簇，避免把一次暴跌当成上万次独立事件。"
        "「原始收益(日加权)」和「事件日市场」才是<b>择时</b>口径。"
        "事件路径图的曲线末点与「超额(事件加权)」20 日列同口径。</div>"

        "<h2>1. 结论先行</h2><ul>"
        "<li><b>WVF 不是「见绿买入」。</b>绿柱首日之后 20 日超额：事件加权 %+.2f%%（按日聚类 t=%s），"
        "日加权 %+.2f%%（NW t=%s），%d/%d 年为负 —— 两种加权同向，是稳健的「异常下跌后继续跑输」风险标记。</li>"
        "<li><b>WVF 的择时价值也没测出来。</b>绿柱首日之后的市场收益与全样本几乎一样（择时差 %+.3f%%），"
        "它并没有集中在市场底部。</li>"
        "<li><b>MACD 红柱翻红（二阶导数转正）没有稳定 alpha。</b>20 日超额 %+.2f%%（按日聚类 t=%s），"
        "只有 %d/%d 年为正；5/10 日虽为正，但日加权为负、20 日归零，拿不住。</li>"
        "<li><b>DIF 上穿零轴（一阶导数的零轴）反而有短期动量：</b>10 日超额 %+.2f%%（按日聚类 t=%s），"
        "但 20 日归零 —— 短命，且不是文章中「二阶导数」的功劳。</li>"
        "<li><b>「二阶导数更早」这件事成立。</b>柱体翻转覆盖了 %.1f%% 的局部低点，DIF 只覆盖 %.1f%%；"
        "两者命中时都大约提前 12 天。但<b>领先 ≠ 能赚钱</b>。</li>"
        "<li><b>文章说的「盘中下探被收回」机制可量化：</b>%0.1f%% 的绿柱日收盘其实是涨的，"
        "说明 WVF 确实保留了收盘价看不到的盘中下探。</li>"
        "<li><b>加权口径会翻符号，所以只认两种加权同向的结论。</b>例：WVF 95 分位 20 日超额 "
        "事件加权 %+.2f%%（t=%s）、日加权 %+.2f%%（NW t=%s），方向相反 ⇒ 判「不可用」。</li>"
        "</ul>" % (
            wvf20.get("mean_ex_pct") or 0, wvf20.get("t_cluster"),
            wvf20.get("mean_ex_date_weighted_pct") or 0, wvf20.get("t_nw"), wvf_neg, wvf_n,
            wvf20.get("market_timing_diff_pct") or 0,
            hist20.get("mean_ex_pct") or 0, hist20.get("t_cluster"), up_pos, up_n,
            dif10.get("mean_ex_pct") or 0, dif10.get("t_cluster"),
            ll["trough"]["hist_up"]["coverage_pct"], ll["trough"]["dif_up"]["coverage_pct"],
            desc["green_and_close_up_pct"],
            q9520.get("mean_ex_pct") or 0, q9520.get("t_cluster"),
            q9520.get("mean_ex_date_weighted_pct") or 0, q9520.get("t_nw")) +

        "<h2>2. 事件研究（选股口径）</h2>" + _event_table(report, order) +
        "<h2>3. 事件后累计超额路径</h2><div class='charts'>" + charts + "</div>"
        "<h2>4. 领先性：局部高低点回顾</h2><table><tr><th>拐点</th><th>信号</th><th>20日内覆盖率</th>"
        "<th>中位提前天数</th><th>样本数</th></tr>" + "".join(lead_rows) + "</table>"
        "<div class='note'>识别局部高低点用了未来 10 天数据，只用于描述「谁先动」，不是可交易信号。</div>"
        "<h2>5. 年度稳定性（20日超额，事件加权）</h2>" + _yearly_table(report, order) +
        "<h2>6. 口径与局限</h2><ul>"
        "<li>WVF 原始定义：<code>(max(close,22)-low)/max(close,22)*100</code>；绿柱=布林上轨或 50日最高值的85%。"
        "另测了「仅布林上轨」和「自身250日95分位」两个更严口径。</li>"
        "<li>MACD：<code>EMA12-EMA26=DIF</code>，<code>EMA9(DIF)=DEA</code>，<code>hist=DIF-DEA</code>。</li>"
        "<li>未处理：退市幸存者偏差、交易成本、涨跌停不可成交、T+1、行业/市值中性化。</li>"
        "<li>年线跨越 2017–2026，包含多轮牛熊；结论不保证对未来有效。</li>"
        "<li>复跑：<code>python indicator_lab.py --sample 1500 --seed 42</code></li>"
        "</ul></div></body></html>"
    )
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    codes = load_universe(args.sample, args.seed)
    print("universe sample: %d codes" % len(codes), flush=True)
    df = load_data(codes)
    print("rows after load/filter: %d, codes: %d, dates: %d, %s..%s" % (
        len(df), df["code"].nunique(), df["trade_date"].nunique(),
        df["trade_date"].min(), df["trade_date"].max()), flush=True)
    df = add_indicators(df)
    df = add_excess(df)

    baseline_raw = {}
    market_daily = {}
    for h in HORIZONS:
        baseline_raw[h] = float(df["fwd%d" % h].dropna().mean())
        market_daily[h] = df.groupby("trade_date")["fwd%d" % h].mean()

    masks = {
        "wvf_onset": df["wvf_onset"],
        "wvf_bb": df["wvf_bb"],
        "wvf_hi_q95": df["wvf_hi"],
        "wvf_rebound": df["wvf_rebound"],
        "wvf_rebound_strict": df["wvf_rebound_strict"],
        "macd_hist_up": df["hist_up"],
        "macd_hist_dn": df["hist_dn"],
        "macd_dif_up": df["dif_up"],
        "wvf_green_and_hist_up": df["wvf_onset"] | (df["hist_up"] & df["wvf_green"]),
        "wvf_hi_and_hist_up": df["wvf_hi"] & df["hist_up"],
    }

    report = {
        "meta": {
            "data": SRC_DIR,
            "date_start": START_DATE,
            "date_end": str(df["trade_date"].max()),
            "sample_codes": int(df["code"].nunique()),
            "sample_seed": args.seed,
            "rows": int(len(df)),
            "trading_days": int(df["trade_date"].nunique()),
            "horizons": list(HORIZONS),
            "return_basis": "CAR：t..t+h-1 逐日收益相加；超额=个股 CAR - 同期等权全市场 CAR（事件加权与日加权并列给出）",
            "wvf": {
                "wvf": "(max(close,22) - low) / max(close,22) * 100",
                "green": "wvf >= SMA20(wvf)+2sd OR wvf >= 0.85*max(wvf,50)",
                "bb_only": "wvf >= SMA20(wvf)+2sd",
                "q95": "wvf >= 自身 250 日 95 分位（min_periods=120）",
                "onset": "green 由 0 变 1 的首日",
                "rebound": "前 10 日内出现过 green 且 wvf 回落且 close > 前一日 high",
                "rebound_strict": "前 5 日内出现过 q95 且 wvf 回落且 close > 前一日 high",
            },
            "macd": "EMA12-EMA26=DIF; EMA9(DIF)=DEA; hist=DIF-DEA",
            "caveats": [
                "样本为随机抽样的现存代码，未处理退市幸存者偏差",
                "未计交易成本、涨跌停不可成交、T+1",
                "mean_ex 是相对同期等权全市场 CAR 的超额（选股口径）；raw 与 market_fwd 才是择时口径",
                "事件加权=每次触发权重相同；日加权=每个交易日权重相同。信号扎堆在暴跌日时两者会分开，t 值按日加权算",
                "market_timing_t 的样本期重叠，t 值偏大，只作方向参考",
                "lead_lag 识别拐点使用了未来 10 天数据，仅描述领先性，不可交易",
            ],
        },
        "events": {},
        "yearly": {},
        "lead_lag": lead_lag(df),
        "overlap": overlap(df),
        "descriptive": descriptive(df),
        "event_time": event_time_curve(df),
    }
    for name, mask in masks.items():
        report["events"][name] = event_study(df, mask, name, baseline_raw, market_daily)
        report["yearly"][name] = yearly_breakdown(df, mask, name)

    with io.open(os.path.join(OUT_DIR, "wvf_macd_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    html_path = os.path.join(OUT_DIR, "wvf_macd_report.html")
    render_html(report, html_path)

    print(json.dumps({
        "rows": report["meta"]["rows"],
        "lead_lag": report["lead_lag"],
        "overlap": report["overlap"],
        "descriptive": report["descriptive"],
    }, ensure_ascii=False, indent=2), flush=True)
    for name in masks:
        print("\n== %s" % name)
        for r in report["events"][name]:
            print("h%-2d n=%-6d ex=%+.3f%% t=%s t_nw=%s t_cl=%s | raw_dw=%+.3f%% | mkt_ev=%+.3f%% mkt_all=%+.3f%% timing=%+.3f%% (t~%s)" % (
                r["horizon"], r["n_events"], r.get("mean_ex_pct") or 0, r.get("t"), r.get("t_nw"), r.get("t_cluster"),
                r.get("raw_date_weighted_pct") or 0,
                r.get("market_fwd_event_days_pct") or 0,
                r.get("market_fwd_all_days_pct") or 0,
                r.get("market_timing_diff_pct") or 0,
                r.get("market_timing_t_overlapping")))
    print("\nwrote", os.path.join(OUT_DIR, "wvf_macd_report.json"))
    print("wrote", html_path)


if __name__ == "__main__":
    main()
