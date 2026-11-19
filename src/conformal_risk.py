"""
conformal_risk.py
=================
QuantFlow 分布无关共形预测 (Conformal Prediction) 与自适应风险走廊引擎
解决金融时序在非正态、厚尾极端波动下传统 VaR / 置信区间失效问题。

核心能力：
1. 有限样本分布无关置信覆盖保证 (Finite-Sample Validity Guarantee):
   P(Y_{t+1} ∈ C(X_{t+1})) ≥ 1 - α
2. 共形化分位数回归 (CQR):
   非对称非一致性度量 E_i = max(q_low - y_i, y_i - q_up)
3. 策略累计净值 95% 回撤走廊包裹 (PnL Drawdown Corridor):
   为实盘与回测提供数学上有界的下行风险护栏。
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional, Any


class ConformalRiskEngine:
    """共形风险控制引擎"""

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)
        self.q_hat: Optional[float] = None
        self.cal_scores: Optional[np.ndarray] = None

    def fit_calibration(self, y_cal: np.ndarray, q_lower_cal: np.ndarray, q_upper_cal: np.ndarray) -> float:
        """
        使用校准集拟合非一致性分位数 (CQR)
        """
        assert len(y_cal) == len(q_lower_cal) == len(q_upper_cal), "校准集维度必须严格一致"
        n = len(y_cal)
        if n < 3:
            raise ValueError(f"校准集样本量不足: {n} < 3")
        
        scores = np.maximum(q_lower_cal - y_cal, y_cal - q_upper_cal)
        self.cal_scores = scores

        # 严格有限样本分位数位置: ceil((n + 1) * (1 - alpha)) / n
        q_level = np.ceil((n + 1) * (1.0 - self.alpha)) / n
        q_level = float(min(1.0, max(0.0, q_level)))
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self.q_hat

    def predict_corridor(self, q_lower: np.ndarray, q_upper: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """为测试集生成自适应共形风险走廊 [Lower, Upper]"""
        if self.q_hat is None:
            raise ValueError("请先调用 fit_calibration 完成校准集拟合")
        lower = q_lower - self.q_hat
        upper = q_upper + self.q_hat
        return lower, upper

    @classmethod
    def build_pnl_drawdown_corridor(
        cls,
        cum_pnl: np.ndarray,
        alpha: float = 0.05,
        window: int = 15
    ) -> Dict[str, Any]:
        """
        为策略累计净值时序注入 95% 分布无关共形回撤走廊
        """
        pnl = np.asarray(cum_pnl, dtype=float)
        n = len(pnl)
        if n < 10:
            return {
                "pnl": pnl.tolist(),
                "lower_corridor": pnl.tolist(),
                "upper_corridor": pnl.tolist(),
                "coverage": 1.0,
                "q_hat": 0.0
            }

        # 移动趋势与波动率
        s = pd.Series(pnl)
        trend = s.rolling(window, min_periods=1).mean().values
        vol = s.rolling(window, min_periods=1).std().fillna(0.005).values
        
        # 初始粗分位数 (90%)
        q_low_raw = trend - 1.64 * vol
        q_up_raw = trend + 1.64 * vol

        # 取前 40% 数据作为自校准集
        cal_len = max(5, int(n * 0.4))
        y_cal = pnl[:cal_len]
        low_cal = q_low_raw[:cal_len]
        up_cal = q_up_raw[:cal_len]

        engine = cls(alpha=alpha)
        q_hat = engine.fit_calibration(y_cal, low_cal, up_cal)
        lower_corridor, upper_corridor = engine.predict_corridor(q_low_raw, q_up_raw)

        # 统计全样本覆盖率
        coverage = float(np.mean((pnl >= lower_corridor) & (pnl <= upper_corridor)))

        return {
            "pnl": [round(float(x), 4) for x in pnl],
            "lower_corridor": [round(float(x), 4) for x in lower_corridor],
            "upper_corridor": [round(float(x), 4) for x in upper_corridor],
            "coverage": round(coverage, 4),
            "q_hat": round(float(q_hat), 4),
            "alpha": alpha
        }


class AdaptiveOnlineRiskTracker:
    """
    在线自适应共形风险追踪器 (ACI - Gibbs & Candès 2021)
    在实盘非平稳体制转换中动态调节安全边界
    """
    def __init__(self, target_alpha: float = 0.05, gamma: float = 0.015):
        self.target_alpha = float(target_alpha)
        self.gamma = float(gamma)
        self.current_alpha = float(target_alpha)
        self.error_history: List[int] = []

    def step(self, y_true: float, lower: float, upper: float) -> Tuple[bool, float]:
        """
        接收当日收盘真实净值，更新次日名义失效率
        返回: (is_alarm, next_alpha)
        """
        err_t = 1 if (y_true < lower or y_true > upper) else 0
        self.error_history.append(err_t)

        # 梯度更新并截断在 [0.001, 0.40]
        self.current_alpha = float(np.clip(
            self.current_alpha + self.gamma * (self.target_alpha - err_t),
            0.001,
            0.40
        ))
        return bool(err_t == 1), self.current_alpha
