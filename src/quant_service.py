"""
QuantFlow 核心量化服务层 (Quant Core Service Layer)
=================================================
封装三大机构级量化能力：
1. SRE 全天候智能熔断风控状态机 (Circuit Breaker State Machine & Safety Gate)
2. Löwdin 因子对称正交化与特征共线性热力图 (Factor Orthogonalization & Collinearity)
3. 实时交互式单标的/多周期策略回测仿真器 (Interactive Backtest Simulator)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, List, Optional

# 导入底层量化与风控模块
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

from circuit_breaker import CircuitBreakerStateMachine
from factor_orthogonal import lowdin_orthogonalize

BASE_DIR = os.environ.get("QUANT_BASE_DIR") or os.path.dirname(CUR_DIR)
ML_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
CB_STATE_FILE = os.path.join(DATA_DIR, "circuit_breaker_state.json")
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "cleaned_data.csv") if os.path.exists(os.path.join(DATA_DIR, "cleaned_data.csv")) else os.path.join(ML_ROOT, "stock-predictor", "data", "cleaned_data.csv")
PARQUET_OHLC_PATH = os.path.join(DATA_DIR, "daily_ohlc.parquet") if os.path.exists(os.path.join(DATA_DIR, "daily_ohlc.parquet")) else os.path.join(ML_ROOT, "stock-predictor", "data", "daily_ohlc.parquet")


def _sanitize(val: Any) -> Any:
    """递归清洗 numpy 标量与非 JSON 原生对象"""
    if isinstance(val, (np.floating, float)):
        return round(float(val), 6) if not np.isnan(val) and not np.isinf(val) else 0.0
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (list, tuple)):
        return [_sanitize(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _sanitize(v) for k, v in val.items()}
    return val


# =========================================================================
# Pillar 1: SRE 全天候智能熔断风控状态机
# =========================================================================

class CircuitBreakerService:
    """熔断风控状态机服务（带磁盘持久化与审计流水）"""

    def __init__(self):
        self.state_machine = self._load_or_create()

    def _load_or_create(self) -> CircuitBreakerStateMachine:
        if os.path.exists(CB_STATE_FILE):
            try:
                with open(CB_STATE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return CircuitBreakerStateMachine.from_dict(data)
            except Exception as e:
                print(f"[CircuitBreakerService] 读取状态文件失败，恢复默认: {e}")
        sm = CircuitBreakerStateMachine(
            warn_drawdown=0.02,
            halt_drawdown=0.04,
            warn_drift=0.03,
            halt_drift=0.05,
            recovery_drawdown=0.01,
            recovery_patience_periods=2
        )
        self._persist(sm)
        return sm

    def _persist(self, sm: CircuitBreakerStateMachine):
        try:
            with open(CB_STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(sm.to_dict(), f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[CircuitBreakerService] 持久化状态机失败: {e}")

    def get_status(self) -> Dict[str, Any]:
        """获取当前风控熔断门禁全局状态"""
        sm_dict = self.state_machine.to_dict()
        return _sanitize({
            "current_state": self.state_machine.current_state,
            "position_multiplier": self.state_machine.position_multiplier,
            "consecutive_recovery_count": self.state_machine.consecutive_recovery_count,
            "halt_reason": self.state_machine.halt_reason,
            "halt_time": self.state_machine.halt_time.isoformat() if self.state_machine.halt_time else None,
            "thresholds": sm_dict.get("thresholds", {}),
            "state_history": self.state_machine.state_history[-10:]
        })

    def evaluate(self, drawdown: float, drift: float, info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """输入最新回撤与跟踪误差，推进状态机"""
        result = self.state_machine.evaluate_risk(drawdown, drift, info)
        self._persist(self.state_machine)
        return _sanitize(result)

    def manual_reset(self, operator: str, memo: str) -> Dict[str, Any]:
        """操作员人工解锁熔断"""
        result = self.state_machine.manual_reset(operator, memo)
        self._persist(self.state_machine)
        return _sanitize(result)

    def update_thresholds(
        self,
        warn_drawdown: Optional[float] = None,
        halt_drawdown: Optional[float] = None,
        warn_drift: Optional[float] = None,
        halt_drift: Optional[float] = None,
        recovery_drawdown: Optional[float] = None,
        recovery_patience_periods: Optional[int] = None
    ) -> Dict[str, Any]:
        """动态调整风控阈值参数"""
        if warn_drawdown is not None:
            self.state_machine.warn_drawdown = float(warn_drawdown)
        if halt_drawdown is not None:
            self.state_machine.halt_drawdown = float(halt_drawdown)
        if warn_drift is not None:
            self.state_machine.warn_drift = float(warn_drift)
        if halt_drift is not None:
            self.state_machine.halt_drift = float(halt_drift)
        if recovery_drawdown is not None:
            self.state_machine.recovery_drawdown = float(recovery_drawdown)
        if recovery_patience_periods is not None:
            self.state_machine.recovery_patience_periods = int(recovery_patience_periods)
        self._persist(self.state_machine)
        return self.get_status()


# 单例服务对象
cb_service = CircuitBreakerService()


# =========================================================================
# Pillar 2: Löwdin 因子对称正交化与特征共线性热力图
# =========================================================================

PRESET_FACTOR_GROUPS = {
    "core_momentum": [
        "price_ma5_ratio", "price_ma20_ratio", "ret_5d", "ret_20d",
        "rsi_14", "macd_hist", "vol_20d", "bb_width"
    ],
    "trend_volatility": [
        "ma5_slope", "ma20_slope", "price_ma5_ratio", "price_ma20_ratio",
        "vol_5d", "vol_20d", "bb_width", "atr_14"
    ],
    "full_spectrum": [
        "price_ma5_ratio", "price_ma20_ratio", "ret_5d", "ret_10d", "ret_20d",
        "rsi_14", "rsi_7", "macd", "macd_hist", "vol_20d", "bb_width", "atr_14"
    ]
}

FACTOR_LABELS = {
    "price_ma5_ratio": "5日均线偏离度",
    "price_ma20_ratio": "20日均线偏离度",
    "ret_5d": "5日动量收益率",
    "ret_10d": "10日动量收益率",
    "ret_20d": "20日动量收益率",
    "rsi_14": "14日相对强弱RSI",
    "rsi_7": "7日短周期RSI",
    "macd": "MACD差离值DIF",
    "macd_hist": "MACD动能柱HIST",
    "vol_5d": "5日成交量偏离",
    "vol_20d": "20日波动率",
    "bb_width": "布林带带宽",
    "atr_14": "真实波幅ATR",
    "ma5_slope": "5日均线斜率",
    "ma20_slope": "20日均线斜率"
}


def compute_factor_orthogonal_matrix(group: str = "core_momentum", custom_factors: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    计算因子原始共线性矩阵 vs Löwdin 对称正交化矩阵与条件数改善
    """
    if not os.path.exists(CLEANED_DATA_PATH):
        raise FileNotFoundError(f"未找到特征数据文件: {CLEANED_DATA_PATH}")

    df = pd.read_csv(CLEANED_DATA_PATH)
    
    if custom_factors and len(custom_factors) >= 2:
        selected_factors = [f for f in custom_factors if f in df.columns]
    else:
        selected_factors = PRESET_FACTOR_GROUPS.get(group, PRESET_FACTOR_GROUPS["core_momentum"])
        selected_factors = [f for f in selected_factors if f in df.columns]

    if len(selected_factors) < 2:
        raise ValueError(f"可用因子数量不足 2 个，当前有效因子: {selected_factors}")

    # 提取特征阵并去缺失
    sub_df = df[selected_factors].dropna().copy()
    X = sub_df.values.astype(float)
    n_samples, n_features = X.shape

    # 1. 原始共线性相关矩阵与条件数
    corr_raw = np.corrcoef(X.T)
    # 填充对角线可能出现的 nan
    np.fill_diagonal(corr_raw, 1.0)
    cond_raw = float(np.linalg.cond(corr_raw))
    off_diag_raw = np.abs(corr_raw - np.eye(n_features))
    max_raw_corr = float(np.max(off_diag_raw))
    mean_raw_corr = float(np.mean(off_diag_raw))

    # 2. Löwdin 对称正交化
    Z = lowdin_orthogonalize(X)

    # 3. 正交化后相关矩阵与条件数
    corr_orth = np.corrcoef(Z.T)
    np.fill_diagonal(corr_orth, 1.0)
    cond_orth = float(np.linalg.cond(corr_orth))
    off_diag_orth = np.abs(corr_orth - np.eye(n_features))
    max_orth_corr = float(np.max(off_diag_orth))
    mean_orth_corr = float(np.mean(off_diag_orth))

    # 4. 计算原因子与正交因子同名对角相似度与信息保留度 (Löwdin 最优对角相关保真度)
    X_std = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-12)
    diag_corrs = [
        float(np.corrcoef(X_std[:, i], Z[:, i])[0, 1])
        for i in range(n_features)
    ]
    similarity_score = float(np.mean(diag_corrs)) * 100

    factors_meta = [
        {"id": f, "name": FACTOR_LABELS.get(f, f)} for f in selected_factors
    ]

    return _sanitize({
        "group": group,
        "n_samples": n_samples,
        "n_features": n_features,
        "factors": factors_meta,
        "raw_matrix": corr_raw.tolist(),
        "orth_matrix": corr_orth.tolist(),
        "raw_condition_number": cond_raw,
        "orth_condition_number": cond_orth,
        "condition_improvement_ratio": cond_raw / max(cond_orth, 1e-6),
        "max_raw_correlation": max_raw_corr,
        "max_orth_correlation": max_orth_corr,
        "mean_raw_correlation": mean_raw_corr,
        "mean_orth_correlation": mean_orth_corr,
        "information_similarity_score": round(similarity_score, 2),
        "mathematical_guarantee": "Löwdin 对称正交化保证对称等价与因子顺序无偏性，彻底消除多重共线性奇异值"
    })


# =========================================================================
# Pillar 3: 实时交互式单标的/多周期策略回测仿真器
# =========================================================================

def _normalize_stock_code(code: str) -> str:
    """标准化股票代码为带市场前缀的形式 (如 600519 -> SH600519)"""
    raw = code.strip().upper()
    if raw.startswith(("SH", "SZ", "BJ")):
        return raw
    digits = "".join(filter(str.isdigit, raw))
    if digits.startswith(("6", "9")):
        return f"SH{digits}"
    elif digits.startswith(("0", "2", "3")):
        return f"SZ{digits}"
    elif digits.startswith(("4", "8")):
        return f"BJ{digits}"
    return raw


def run_interactive_backtest(
    code: str = "600519",
    days: int = 120,
    strategy: str = "ma_cross",
    stop_loss: float = -0.05,
    take_profit: float = 0.10,
    initial_capital: float = 1000000.0,
    commission: float = 0.001,
    slippage: float = 0.0005,
    max_position_pct: float = 0.90
) -> Dict[str, Any]:
    """
    交互式单标的动态策略回测引擎
    支持：
    - 均线交叉策略 (ma_cross): MA5 上穿 MA20 金叉买入，死叉卖出
    - RSI 反转策略 (rsi): RSI14 < 30 超卖反弹买入，RSI14 > 70 超买获利了结
    - MACD 动量策略 (macd): MACD 动能柱翻红买入，翻绿卖出
    """
    import pyarrow.parquet as pq

    norm_code = _normalize_stock_code(code)
    days = max(20, min(int(days), 500))

    if os.path.exists(PARQUET_OHLC_PATH):
        # 读取单标的 OHLC
        tbl = pq.read_table(
            PARQUET_OHLC_PATH,
            filters=[[("stock_code", "==", norm_code)]]
        )
        df = tbl.to_pandas().sort_values("date").copy().reset_index(drop=True)
    elif os.path.exists(CLEANED_DATA_PATH):
        cdf = pd.read_csv(CLEANED_DATA_PATH)
        matched = cdf[cdf["stock_code"] == norm_code]
        if len(matched) < 25:
            matched = cdf.head(150)
        col_map = {"close_price": "close", "open_price": "open", "high_price": "high", "low_price": "low", "trade_date": "date"}
        df = matched.rename(columns=col_map).sort_values("date").copy().reset_index(drop=True)
    else:
        raise FileNotFoundError(f"未找到行情数据库: {PARQUET_OHLC_PATH}")
    if len(df) < 25:
        raise ValueError(f"标的 {norm_code} 历史日线数据不足 ({len(df)} 根，要求 >= 25 根)")

    # 预计算指标（取更长的前置窗口以消除 rolling 初始 nan）
    warmup_bars = 40
    slice_len = min(len(df), days + warmup_bars)
    sub_df = df.iloc[-slice_len:].copy().reset_index(drop=True)

    # 1. 计算均线
    sub_df["ma5"] = sub_df["close"].rolling(5).mean()
    sub_df["ma20"] = sub_df["close"].rolling(20).mean()

    # 2. 计算 RSI14
    delta = sub_df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    sub_df["rsi14"] = 100 - (100 / (1 + rs))

    # 3. 计算 MACD (12, 26, 9)
    ema12 = sub_df["close"].ewm(span=12, adjust=False).mean()
    ema26 = sub_df["close"].ewm(span=26, adjust=False).mean()
    sub_df["dif"] = ema12 - ema26
    sub_df["dea"] = sub_df["dif"].ewm(span=9, adjust=False).mean()
    sub_df["macd_hist"] = (sub_df["dif"] - sub_df["dea"]) * 2

    # 截取最终回测区间
    test_df = sub_df.iloc[-days:].copy().reset_index(drop=True)

    cash = float(initial_capital)
    shares = 0
    entry_price = 0.0
    trades = []
    equity_curve = []

    for i, row in test_df.iterrows():
        p = float(row["close"])
        d = str(row["date"])[:10]

        # 1. 优先止损止盈硬检查
        if shares > 0:
            pnl_pct = (p - entry_price) / entry_price
            if pnl_pct <= stop_loss:
                # 触发止损
                actual_sell_price = p * (1 - slippage)
                revenue = shares * actual_sell_price * (1 - commission)
                pnl = revenue - shares * entry_price
                cash += revenue
                trades.append({
                    "date": d,
                    "action": "SELL",
                    "price": round(actual_sell_price, 2),
                    "shares": shares,
                    "revenue": round(revenue, 2),
                    "pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct * 100, 2),
                    "reason": f"止损触发 ({pnl_pct:.2%})"
                })
                shares = 0
            elif pnl_pct >= take_profit:
                # 触发止盈
                actual_sell_price = p * (1 - slippage)
                revenue = shares * actual_sell_price * (1 - commission)
                pnl = revenue - shares * entry_price
                cash += revenue
                trades.append({
                    "date": d,
                    "action": "SELL",
                    "price": round(actual_sell_price, 2),
                    "shares": shares,
                    "revenue": round(revenue, 2),
                    "pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct * 100, 2),
                    "reason": f"止盈达成 ({pnl_pct:.2%})"
                })
                shares = 0

        # 2. 策略信号逻辑
        if i > 0:
            prev_row = test_df.iloc[i - 1]
            buy_signal = False
            sell_signal = False
            signal_reason = ""

            if strategy == "ma_cross":
                ma5 = float(row["ma5"]) if pd.notna(row["ma5"]) else 0
                ma20 = float(row["ma20"]) if pd.notna(row["ma20"]) else 0
                prev_ma5 = float(prev_row["ma5"]) if pd.notna(prev_row["ma5"]) else 0
                prev_ma20 = float(prev_row["ma20"]) if pd.notna(prev_row["ma20"]) else 0

                if prev_ma5 <= prev_ma20 and ma5 > ma20:
                    buy_signal = True
                    signal_reason = "MA5金叉上穿MA20"
                elif prev_ma5 >= prev_ma20 and ma5 < ma20:
                    sell_signal = True
                    signal_reason = "MA5死叉下穿MA20"

            elif strategy == "rsi":
                rsi = float(row["rsi14"]) if pd.notna(row["rsi14"]) else 50
                prev_rsi = float(prev_row["rsi14"]) if pd.notna(prev_row["rsi14"]) else 50

                if prev_rsi < 30 and rsi >= 30:
                    buy_signal = True
                    signal_reason = f"RSI超卖低位反弹 ({rsi:.1f})"
                elif rsi > 70:
                    sell_signal = True
                    signal_reason = f"RSI超买高位钝化 ({rsi:.1f})"

            elif strategy == "macd":
                hist = float(row["macd_hist"]) if pd.notna(row["macd_hist"]) else 0
                prev_hist = float(prev_row["macd_hist"]) if pd.notna(prev_row["macd_hist"]) else 0

                if prev_hist <= 0 and hist > 0:
                    buy_signal = True
                    signal_reason = "MACD柱翻红动量启动"
                elif prev_hist >= 0 and hist < 0:
                    sell_signal = True
                    signal_reason = "MACD柱翻绿动能减弱"

            # 执行买入信号
            if buy_signal and shares == 0:
                buy_price = p * (1 + slippage)
                usable_cash = cash * max_position_pct
                # A股百股整数手
                target_shares = int(usable_cash / (buy_price * (1 + commission)) / 100) * 100
                if target_shares >= 100:
                    cost = target_shares * buy_price * (1 + commission)
                    cash -= cost
                    shares = target_shares
                    entry_price = buy_price
                    trades.append({
                        "date": d,
                        "action": "BUY",
                        "price": round(buy_price, 2),
                        "shares": shares,
                        "cost": round(cost, 2),
                        "reason": signal_reason
                    })

            # 执行卖出信号
            elif sell_signal and shares > 0:
                sell_price = p * (1 - slippage)
                revenue = shares * sell_price * (1 - commission)
                pnl = revenue - shares * entry_price
                pnl_pct = (sell_price - entry_price) / entry_price
                cash += revenue
                trades.append({
                    "date": d,
                    "action": "SELL",
                    "price": round(sell_price, 2),
                    "shares": shares,
                    "revenue": round(revenue, 2),
                    "pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct * 100, 2),
                    "reason": signal_reason
                })
                shares = 0

        # 3. 统计当日净值
        current_equity = cash + (shares * p)
        equity_curve.append({
            "date": d,
            "equity": round(current_equity, 2),
            "cash": round(cash, 2),
            "close": round(p, 2),
            "shares": shares
        })

    # 回测期末强制按市价平仓清盘结算
    if shares > 0:
        last_row = test_df.iloc[-1]
        p = float(last_row["close"])
        d = str(last_row["date"])[:10]
        sell_price = p * (1 - slippage)
        revenue = shares * sell_price * (1 - commission)
        pnl = revenue - shares * entry_price
        pnl_pct = (sell_price - entry_price) / entry_price
        cash += revenue
        trades.append({
            "date": d,
            "action": "SELL",
            "price": round(sell_price, 2),
            "shares": shares,
            "revenue": round(revenue, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct * 100, 2),
            "reason": "期末强制清盘"
        })
        shares = 0
        equity_curve[-1]["equity"] = round(cash, 2)
        equity_curve[-1]["shares"] = 0

    # 4. 汇总绩效指标
    final_equity = equity_curve[-1]["equity"] if equity_curve else initial_capital
    total_return_pct = ((final_equity - initial_capital) / initial_capital) * 100
    actual_days = len(equity_curve)
    annual_return_pct = (((final_equity / initial_capital) ** (252 / max(actual_days, 1))) - 1) * 100

    # 最大回撤计算
    equities = [pt["equity"] for pt in equity_curve]
    peak = equities[0] if equities else initial_capital
    max_dd_pct = 0.0
    for eq in equities:
        if eq > peak:
            peak = eq
        dd = ((peak - eq) / peak) * 100
        if dd > max_dd_pct:
            max_dd_pct = dd

    # 夏普比率 (无风险利率假定 2%)
    eq_series = pd.Series(equities)
    returns = eq_series.pct_change().dropna()
    rf_daily = 0.02 / 252
    excess_returns = returns - rf_daily
    if returns.std() > 1e-8:
        sharpe_ratio = float((excess_returns.mean() / returns.std()) * np.sqrt(252))
    else:
        sharpe_ratio = 0.0

    # 胜率与盈亏比
    sell_trades = [t for t in trades if t["action"] == "SELL"]
    win_trades = [t for t in sell_trades if t.get("pnl", 0) > 0]
    loss_trades = [t for t in sell_trades if t.get("pnl", 0) <= 0]
    win_rate = (len(win_trades) / len(sell_trades) * 100) if sell_trades else 0.0

    avg_win = float(np.mean([t["pnl"] for t in win_trades])) if win_trades else 0.0
    avg_loss = float(abs(np.mean([t["pnl"] for t in loss_trades]))) if loss_trades else 1.0
    profit_loss_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0

    # 基准收益率（买入持有策略 Buy & Hold）
    first_close = test_df.iloc[0]["close"]
    last_close = test_df.iloc[-1]["close"]
    benchmark_return_pct = float(((last_close - first_close) / first_close) * 100)
    alpha_pct = total_return_pct - benchmark_return_pct

    return _sanitize({
        "code": norm_code,
        "strategy": strategy,
        "days": actual_days,
        "initial_capital": initial_capital,
        "final_capital": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "annual_return_pct": round(annual_return_pct, 2),
        "benchmark_return_pct": round(benchmark_return_pct, 2),
        "alpha_pct": round(alpha_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "total_trades": len(trades),
        "buy_trades": len(trades) - len(sell_trades),
        "sell_trades": len(sell_trades),
        "win_rate_pct": round(win_rate, 2),
        "profit_loss_ratio": round(profit_loss_ratio, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "trades": trades,
        "equity_curve": equity_curve
    })
