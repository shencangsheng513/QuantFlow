"""
市场状态自适应与宏观环境识别引擎 (Market Regime Detection Engine)
===========================================================
遵循专业级量化投资理论，金融市场呈现显著的区制转换（Regime Shifts）。
本引擎基于宽基市场代理池（或基准标的）的滚动量价与实际波动率分位数，
动态识别当前市场所处的宏观区制，并输出自适应风控乘数与主导策略建议。

支持四大宏观市场状态：
1. BULL_MOMENTUM (多头趋势单边)      - 建议仓位 100%~110%，动量突破与均线金叉策略主导
2. BEAR_PANIC (高波恐慌下跌)        - 建议仓位 20%~30%，SRE 熔断门槛收紧，防御/反向做空
3. SIDEWAYS_CONSOLIDATION (低波区间盘整) - 建议仓位 60%~70%，RSI 超买超卖与均值回归策略主导
4. HIGH_VOL_CHOPPY (高波剧烈拉锯)    - 建议仓位 40%~50%，宽幅震荡洗盘，缩减敞口并提高止损敏感度
"""

import os
import sys
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("QUANT_BASE_DIR") or os.path.dirname(CUR_DIR)
ML_ROOT = os.path.dirname(BASE_DIR)
PARQUET_OHLC_PATH = os.path.join(ML_ROOT, "stock-predictor", "data", "daily_ohlc.parquet")

# 默认宽基代理股票（覆盖金融、消费、科技龙头，具备全市场代表性）
DEFAULT_PROXY_SYMBOLS = ["SH600519", "SH601318", "SH600036", "SZ000858", "SZ000001"]


def _sanitize(val: Any) -> Any:
    """递归清洗 numpy 标量与特殊浮点数"""
    if isinstance(val, (np.floating, float)):
        return round(float(val), 4) if not np.isnan(val) and not np.isinf(val) else 0.0
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (list, tuple)):
        return [_sanitize(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _sanitize(v) for k, v in val.items()}
    return val


def detect_market_regime(
    symbols: Optional[List[str]] = None,
    lookback_days: int = 180,
    parquet_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    量化识别当前宏观市场环境 (Market Regime)
    """
    import pyarrow.parquet as pq

    target_path = parquet_path or PARQUET_OHLC_PATH
    active_symbols = symbols or DEFAULT_PROXY_SYMBOLS
    try:
        if os.path.exists(target_path):
            tbl = pq.read_table(
                target_path,
                filters=[[("stock_code", "in", active_symbols)]]
            )
            raw_df = tbl.to_pandas()
        else:
            local_c = os.path.join(BASE_DIR, "data", "cleaned_data.csv")
            if not os.path.exists(local_c):
                local_c = os.path.join(r"D:\ML_Projects\stock-predictor\data\cleaned_data.csv")
            if os.path.exists(local_c):
                cdf = pd.read_csv(local_c)
                raw_df = cdf.rename(columns={"trade_date": "date", "close_price": "close"})[["date", "stock_code", "close"]].copy()
            else:
                return _fallback_regime("未找到历史行情数据库，返回中性默认区制")
        if len(raw_df) < 30:
            return _fallback_regime("历史数据量不足以完成状态机推断")
    except Exception as e:
        return _fallback_regime(f"行情数据解析异常: {e}")

    # 构建等权宽基市场合成收益率序列与收盘指数
    pvt = raw_df.pivot(index="date", columns="stock_code", values="close").ffill().dropna()
    if len(pvt) < 60:
        return _fallback_regime("标的对齐后有效交易日不足")

    # 取最近 lookback_days 窗口 (最少保留 60 天以稳定计算 MA60)
    sub_pvt = pvt.iloc[-max(lookback_days, 60):].copy()
    daily_returns = sub_pvt.pct_change().mean(axis=1).dropna()
    
    # 模拟合成净值指数 (基期 1000)
    composite_price = (1.0 + daily_returns).cumprod() * 1000.0

    # 1. 趋势维度指标
    ma20 = composite_price.rolling(20).mean()
    ma60 = composite_price.rolling(60).mean()
    
    current_price = float(composite_price.iloc[-1])
    curr_ma20 = float(ma20.iloc[-1])
    curr_ma60 = float(ma60.iloc[-1]) if pd.notna(ma60.iloc[-1]) else curr_ma20

    ma_spread_pct = (curr_ma20 - curr_ma60) / curr_ma60 * 100.0
    price_to_ma20_pct = (current_price - curr_ma20) / curr_ma20 * 100.0

    # 2. 动量维度指标
    roc20 = (composite_price.iloc[-1] - composite_price.iloc[-21]) / composite_price.iloc[-21] * 100.0 if len(composite_price) > 21 else 0.0

    # RSI 14
    delta = composite_price.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi14 = float(100.0 - (100.0 / (1.0 + rs.iloc[-1]))) if len(rs) > 0 and pd.notna(rs.iloc[-1]) else 50.0

    # 3. 波动率与极值分位数 (20日年化实际波动率)
    rolling_vol20 = daily_returns.rolling(20).std() * np.sqrt(252) * 100.0
    current_vol20 = float(rolling_vol20.iloc[-1]) if pd.notna(rolling_vol20.iloc[-1]) else 18.0

    # 计算历史波动率分位数 (历史同期水平)
    valid_vols = rolling_vol20.dropna()
    if len(valid_vols) > 10:
        vol_percentile = float((valid_vols < current_vol20).mean())
    else:
        vol_percentile = 0.50

    # 4. 区制判定状态机 (Regime Decision Matrix)
    # 阈值：vol_percentile >= 0.70 为高波，ma_spread_pct > 1.0 为多头，< -1.5 为空头
    if vol_percentile >= 0.70 and ma_spread_pct < -1.5 and rsi14 < 45.0:
        regime = "BEAR_PANIC"
        regime_cn = "高波恐慌空头"
        position_multiplier = 0.30
        favored_strategies = ["现金防守", "严格SRE熔断保护", "反向做空/看空对冲"]
        circuit_breaker_tighten = True
        confidence = round(min(0.95, 0.65 + (vol_percentile - 0.70) + abs(ma_spread_pct) * 0.05), 2)
        summary = "市场受恐慌情绪与高波动压制，长短期均线死叉发散，建议全面压低权益敞口并收紧风控熔断线。"

    elif ma_spread_pct > 0.8 and price_to_ma20_pct > -0.5 and rsi14 >= 50.0 and vol_percentile < 0.75:
        regime = "BULL_MOMENTUM"
        regime_cn = "多头趋势单边"
        position_multiplier = 1.00
        favored_strategies = ["双均线金叉突破", "动量龙头轮动", "回踩MA20加仓"]
        circuit_breaker_tighten = False
        confidence = round(min(0.95, 0.60 + ma_spread_pct * 0.05 + (1.0 - vol_percentile) * 0.2), 2)
        summary = "市场处于健康的多头趋势通道，均线多头排列且波动率适中，适合顺势持仓并放大动量策略配置。"

    elif vol_percentile >= 0.65 and abs(ma_spread_pct) <= 2.0:
        regime = "HIGH_VOL_CHOPPY"
        regime_cn = "高波宽幅震荡"
        position_multiplier = 0.50
        favored_strategies = ["宽幅布林带上下轨高抛低吸", "紧密移动止损", "轻仓低频操作"]
        circuit_breaker_tighten = True
        confidence = round(min(0.90, 0.55 + vol_percentile * 0.3), 2)
        summary = "多空剧烈博弈，实际波动率处于高分位但趋势方向不明朗，易产生双向扫损，建议缩减敞口以防御为主。"

    else:
        regime = "SIDEWAYS_CONSOLIDATION"
        regime_cn = "低波区间盘整"
        position_multiplier = 0.70
        favored_strategies = ["RSI超跌反弹", "网格交易", "高股息防御性资产配置"]
        circuit_breaker_tighten = False
        confidence = round(min(0.85, 0.60 + (0.6 - vol_percentile) * 0.2), 2)
        summary = "市场处于低波箱体整理状态，缺乏明显单边推升动力，建议采取波段均值回归策略。"

    # 近20日合成净值历史微缩图数据 (供前端迷你图渲染)
    recent_curve = [
        {"date": str(d)[:10], "value": round(float(v), 2)}
        for d, v in composite_price.iloc[-20:].items()
    ]

    return _sanitize({
        "ok": True,
        "regime": regime,
        "regime_cn": regime_cn,
        "confidence": confidence,
        "position_multiplier": position_multiplier,
        "circuit_breaker_tighten": circuit_breaker_tighten,
        "favored_strategies": favored_strategies,
        "summary": summary,
        "metrics": {
            "current_index_level": round(current_price, 2),
            "ma20": round(curr_ma20, 2),
            "ma60": round(curr_ma60, 2),
            "ma_spread_pct": round(ma_spread_pct, 2),
            "price_to_ma20_pct": round(price_to_ma20_pct, 2),
            "roc20_pct": round(roc20, 2),
            "rsi14": round(rsi14, 2),
            "annualized_vol20_pct": round(current_vol20, 2),
            "vol_percentile": round(vol_percentile, 4),
            "sample_stocks_count": len(active_symbols),
            "lookback_days": len(composite_price)
        },
        "recent_curve": recent_curve
    })


def _fallback_regime(reason: str) -> Dict[str, Any]:
    """兜底默认中性状态"""
    return {
        "ok": False,
        "regime": "SIDEWAYS_CONSOLIDATION",
        "regime_cn": "低波区间盘整 (兜底)",
        "confidence": 0.50,
        "position_multiplier": 0.70,
        "circuit_breaker_tighten": False,
        "favored_strategies": ["RSI均值回归", "风险平价分散"],
        "summary": f"系统采用中性防御区制配置（原因: {reason}）。",
        "metrics": {
            "annualized_vol20_pct": 18.0,
            "vol_percentile": 0.50,
            "rsi14": 50.0
        },
        "recent_curve": []
    }
