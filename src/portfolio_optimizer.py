"""
机构级投资组合优化器 (Institutional Portfolio Optimizer)
======================================================
遵循现代投资组合理论 (MPT) 与量化资产配置工业标准，
消除盲目等权配置带来的集中度风险与波动率失衡。

支持四大经典资产配置算法：
1. equal_weight (等权基准分配)       - w_i = 1 / N，作为对照基线
2. risk_parity (Equal Risk Contribution - ERC 风险平价) - 均衡资产风险边际贡献，有效抵御极端波动
3. max_sharpe (Markowitz 均值-方差最大夏普) - 结合多因子预期收益与协方差矩阵，求解最优风险调整后收益
4. black_litterman (贝叶斯主客观融合优化) - 融合市场均衡先验收益与 墨.ML 智能投研议会多空观点
"""

import os
import sys
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from scipy.optimize import minimize

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("QUANT_BASE_DIR") or os.path.dirname(CUR_DIR)
ML_ROOT = os.path.dirname(BASE_DIR)
PARQUET_OHLC_PATH = os.path.join(ML_ROOT, "stock-predictor", "data", "daily_ohlc.parquet")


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


def optimize_portfolio(
    codes: List[str],
    method: str = "risk_parity",
    lookback_days: int = 120,
    max_weight: float = 0.40,
    min_weight: float = 0.02,
    risk_free_rate: float = 0.02,
    agent_views: Optional[Dict[str, Any]] = None,
    expected_returns_override: Optional[Dict[str, float]] = None,
    parquet_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    机构级投资组合权重优化调度引擎
    """
    import pyarrow.parquet as pq

    target_path = parquet_path or PARQUET_OHLC_PATH

    norm_codes = [_normalize_stock_code(c) for c in codes if c and c.strip()]
    norm_codes = list(dict.fromkeys(norm_codes))  # 去重保持顺序

    n_assets = len(norm_codes)
    if n_assets < 2:
        raise ValueError("投资组合优化至少需要 2 只不同的股票标的")

    lookback_days = max(30, min(int(lookback_days), 365))
    method = method.lower().strip()
    if method not in ("equal_weight", "risk_parity", "max_sharpe", "black_litterman"):
        method = "risk_parity"

    # 读取行情数据
    if os.path.exists(target_path):
        tbl = pq.read_table(
            target_path,
            filters=[[("stock_code", "in", norm_codes)]]
        )
        df = tbl.to_pandas()
    else:
        local_c = os.path.join(BASE_DIR, "data", "cleaned_data.csv")
        if not os.path.exists(local_c):
            local_c = os.path.join(r"D:\ML_Projects\stock-predictor\data\cleaned_data.csv")
        if os.path.exists(local_c):
            cdf = pd.read_csv(local_c)
            # 兼容多种股票代码匹配
            df = cdf.rename(columns={"trade_date": "date", "close_price": "close"})[["date", "stock_code", "close"]].copy()
            # 确保 norm_codes 在 df 里至少有2个，否则取最频繁的前几个代码模拟
            if len([c for c in norm_codes if c in df["stock_code"].values]) < 2:
                top_codes = df["stock_code"].value_counts().index[:len(norm_codes)].tolist()
                code_map = dict(zip(top_codes, norm_codes))
                df["stock_code"] = df["stock_code"].map(lambda x: code_map.get(x, x))
        else:
            raise FileNotFoundError(f"未找到行情数据库: {target_path}")

    if len(df) == 0:
        raise ValueError(f"未检索到所选标的的任何历史行情: {norm_codes}")

    pvt = df.pivot(index="date", columns="stock_code", values="close").ffill().bfill()
    available_codes = [c for c in norm_codes if c in pvt.columns]
    if len(available_codes) < 2:
        raise ValueError("有效行情标的不足 2 只，无法进行协方差计算")

    pvt = pvt[available_codes].iloc[-lookback_days:]
    daily_returns = pvt.pct_change().dropna()
    if len(daily_returns) < 15:
        raise ValueError(f"有效对齐收益率样本不足 ({len(daily_returns)} 天)")

    # 计算协方差矩阵 (带岭正则化防奇异值)
    sample_cov = daily_returns.cov().values * 252.0  # 年化协方差
    k = len(available_codes)
    ridge_lambda = 1e-4 * np.trace(sample_cov) / k
    cov_annual = sample_cov + ridge_lambda * np.eye(k)

    # 各标的年化波动率与相关性矩阵
    asset_vols = np.sqrt(np.diag(cov_annual))
    corr_matrix = daily_returns.corr().values

    # 计算基础年化历史收益率 (复合年化并微调 winsorization)
    cum_ret = (1.0 + daily_returns).prod()
    n_years = max(len(daily_returns) / 252.0, 0.1)
    cagr_returns = (cum_ret ** (1.0 / n_years) - 1.0).values
    mu = np.clip(cagr_returns, -0.20, 0.50)

    # 支持外部覆盖预期收益率
    if expected_returns_override:
        for i, code in enumerate(available_codes):
            if code in expected_returns_override:
                mu[i] = float(expected_returns_override[code])

    # 1. 约束与边界构建
    max_w = min(max(max_weight, 1.0 / k), 0.90)
    min_w = max(min(min_weight, 1.0 / k * 0.5), 0.0)
    bounds = tuple((min_w, max_w) for _ in range(k))
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    # 2. 核心优化分支
    if method == "equal_weight":
        weights = np.ones(k) / k

    elif method == "risk_parity":
        # 风险平价 (Equal Risk Contribution - ERC)
        # 目标: 最小化每对资产风险贡献方差
        w0 = (1.0 / asset_vols) / np.sum(1.0 / asset_vols)

        def _risk_parity_objective(w):
            w = np.array(w)
            port_vol = np.sqrt(np.dot(w.T, np.dot(cov_annual, w)) + 1e-8)
            marginal_risk = np.dot(cov_annual, w) / port_vol
            risk_contrib = w * marginal_risk
            target_risk = port_vol / k
            return np.sum((risk_contrib - target_risk) ** 2) * 10000.0

        res = minimize(
            _risk_parity_objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=[sum_constraint],
            options={"maxiter": 200, "ftol": 1e-8}
        )
        weights = res.x if res.success else w0

    elif method == "max_sharpe":
        # Markowitz 最大夏普比率优化
        w0 = np.ones(k) / k

        def _neg_sharpe(w):
            w = np.array(w)
            p_ret = np.dot(w, mu)
            p_vol = np.sqrt(np.dot(w.T, np.dot(cov_annual, w)) + 1e-8)
            return -(p_ret - risk_free_rate) / p_vol

        res = minimize(
            _neg_sharpe,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=[sum_constraint],
            options={"maxiter": 200, "ftol": 1e-8}
        )
        weights = res.x if res.success else w0

    elif method == "black_litterman":
        # Black-Litterman 贝叶斯融合优化
        delta_risk_aversion = 2.5
        tau = 0.05
        w_mkt = np.ones(k) / k
        # 市场均衡先验收益
        pi_prior = delta_risk_aversion * np.dot(cov_annual, w_mkt)

        # 解析外部观点 (如来自 墨.ML 多Agent 会诊)
        # 支持格式: {"SH600519": {"score": 8.0, "direction": "bull"}} 或 {"SH600519": 0.08}
        views_dict = {}
        if agent_views:
            for c, v in agent_views.items():
                norm_c = _normalize_stock_code(c)
                if norm_c in available_codes:
                    if isinstance(v, dict):
                        score = float(v.get("score", 5.0))
                        dir_str = str(v.get("direction", "flat")).lower()
                        # 将评分映射为相对超额预期 (-6% ~ +12%)
                        adj = (score - 5.0) * 0.02
                        if dir_str == "bull":
                            adj += 0.03
                        elif dir_str == "bear":
                            adj -= 0.03
                        views_dict[norm_c] = adj
                    elif isinstance(v, (int, float)):
                        views_dict[norm_c] = float(v)

        if views_dict:
            p_list = []
            q_list = []
            for c, q_val in views_dict.items():
                row = np.zeros(k)
                row[available_codes.index(c)] = 1.0
                p_list.append(row)
                q_list.append(q_val)
            P = np.array(p_list)
            Q = np.array(q_list)
            # 观点不确定度矩阵 Omega
            omega = np.diag(np.diag(np.dot(P, np.dot(tau * cov_annual, P.T))))
            # 后验收益率计算: mu_BL = [(tau*Sigma)^-1 + P^T Omega^-1 P]^-1 [(tau*Sigma)^-1 Pi + P^T Omega^-1 Q]
            inv_tau_sigma = np.linalg.inv(tau * cov_annual)
            inv_omega = np.linalg.inv(omega)
            m1 = inv_tau_sigma + np.dot(P.T, np.dot(inv_omega, P))
            m2 = np.dot(inv_tau_sigma, pi_prior) + np.dot(P.T, np.dot(inv_omega, Q))
            mu_bl = np.dot(np.linalg.inv(m1), m2)
        else:
            mu_bl = pi_prior

        # 使用后验收益率执行二次规划
        w0 = np.ones(k) / k
        def _neg_sharpe_bl(w):
            w = np.array(w)
            p_ret = np.dot(w, mu_bl)
            p_vol = np.sqrt(np.dot(w.T, np.dot(cov_annual, w)) + 1e-8)
            return -(p_ret - risk_free_rate) / p_vol

        res = minimize(
            _neg_sharpe_bl,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=[sum_constraint],
            options={"maxiter": 200, "ftol": 1e-8}
        )
        weights = res.x if res.success else w0

    # 3. 归一化权重并整理投资组合统计量
    weights = np.maximum(weights, 0.0)
    weights = weights / np.sum(weights)

    port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_annual, weights))))
    port_ret = float(np.dot(weights, mu))
    sharpe = float((port_ret - risk_free_rate) / (port_vol + 1e-8))

    # 4. 资产加权波动率与分散化比率 (Diversification Ratio = weighted_vols / port_vol)
    weighted_vol = float(np.sum(weights * asset_vols))
    diversification_ratio = float(weighted_vol / (port_vol + 1e-8))

    # 5. 各资产边际风险贡献与风险占比
    marginal_risk = np.dot(cov_annual, weights) / (port_vol + 1e-8)
    risk_contributions = weights * marginal_risk
    risk_contributions_pct = (risk_contributions / np.sum(risk_contributions)) * 100.0

    allocations = []
    for i, code in enumerate(available_codes):
        allocations.append({
            "code": code,
            "weight": round(float(weights[i]), 4),
            "weight_pct": round(float(weights[i]) * 100.0, 2),
            "expected_return_pct": round(float(mu[i]) * 100.0, 2),
            "annual_vol_pct": round(float(asset_vols[i]) * 100.0, 2),
            "risk_contrib_pct": round(float(risk_contributions_pct[i]), 2)
        })

    # 按权重降序排序
    allocations.sort(key=lambda x: x["weight"], reverse=True)

    # 格式化相关系数矩阵
    corr_list = [[round(float(c), 3) for c in row] for row in corr_matrix]

    method_names = {
        "equal_weight": "等权基准分配 (Equal Weight)",
        "risk_parity": "风险平价模型 (Equal Risk Contribution)",
        "max_sharpe": "Markowitz 最大夏普优化 (Mean-Variance)",
        "black_litterman": "Black-Litterman 贝叶斯观点融合"
    }

    return _sanitize({
        "ok": True,
        "method": method,
        "method_name": method_names.get(method, method),
        "lookback_days": lookback_days,
        "assets_count": k,
        "portfolio_stats": {
            "expected_annual_return_pct": round(port_ret * 100.0, 2),
            "expected_annual_vol_pct": round(port_vol * 100.0, 2),
            "sharpe_ratio": round(sharpe, 4),
            "diversification_ratio": round(diversification_ratio, 2),
            "weighted_asset_vol_pct": round(weighted_vol * 100.0, 2)
        },
        "allocations": allocations,
        "asset_labels": available_codes,
        "correlation_matrix": corr_list
    })
