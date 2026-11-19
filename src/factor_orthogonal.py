"""
因子正交化与异方差残差剥离模块 (Factor Orthogonalization & WLS)
=============================================================
吸收《专业级量化研究手册》第 3、4 模块规范：
1. 勒夫丁（Löwdin）对称正交化：最小信息扰动下解决均线/动量因子的多重共线性
2. 受限加权最小二乘（WLS）：流通市值平方根加权剥离残差，消除大盘/小微盘异方差
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

def lowdin_orthogonalize(X: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    勒夫丁（Löwdin）对称正交化
    
    目标：寻找一组相互正交的因子 Z，使得 Z 与原因子 X 的距离 ||Z - X||_F 最小。
    相比施密特（Gram-Schmidt）正交化，彻底消除了因子排布顺序的主观偏差。
    
    公式：
    Z = X * (X^T X)^{-1/2}
    分解 X^T X = V * Lambda * V^T
    (X^T X)^{-1/2} = V * Lambda^{-1/2} * V^T
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X 必须是二维数组，当前维度: {X.ndim}")

    n_samples, n_features = X.shape
    if n_features == 0 or n_samples == 0:
        return X.copy()

    # 标准化去中心（零方差因子保护）
    std_vals = np.std(X, axis=0)
    zero_std_mask = std_vals < eps
    std_vals[zero_std_mask] = 1.0
    X_norm = (X - np.mean(X, axis=0)) / std_vals
    if np.any(zero_std_mask):
        X_norm[:, zero_std_mask] = 0.0

    # 计算协方差/内积矩阵 S = X^T * X
    S = np.dot(X_norm.T, X_norm) / n_samples

    # 特征值分解（S 是对称半正定矩阵）
    eigvals, eigvecs = np.linalg.eigh(S)

    # 摩尔-彭罗斯伪逆截断（Moore-Penrose Pseudo-Inverse Truncation）
    # 彻底杜绝秩亏（Rank-deficient）或完全共线时 1/sqrt(lambda) 引起的数值爆炸
    max_eig = np.max(eigvals)
    if max_eig <= eps:
        return np.zeros_like(X_norm)

    tol = max_eig * max(n_samples, n_features) * np.finfo(float).eps * 10
    inv_sqrt_eig = np.zeros_like(eigvals)
    valid_mask = eigvals > tol
    inv_sqrt_eig[valid_mask] = 1.0 / np.sqrt(eigvals[valid_mask])

    # 计算 S^{-1/2} = V * diag(inv_sqrt_eig) * V^T
    S_inv_sqrt = np.dot(eigvecs * inv_sqrt_eig, eigvecs.T)

    # 正交矩阵 Z = X_norm * S_inv_sqrt
    Z = np.dot(X_norm, S_inv_sqrt)

    return Z

def wls_residual_peeling(
    y: np.ndarray,
    factors: np.ndarray,
    market_caps: np.ndarray,
    eps: float = 1e-8
) -> np.ndarray:
    """
    流通市值平方根加权的加权最小二乘（WLS）残差剥离
    
    解决金融截面数据的严重异方差问题。
    权重：w_i = sqrt(market_cap_i)
    残差：residual = y - factors * beta
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(factors, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n_samples = len(y)
    # 常数项
    X_with_const = np.column_stack([np.ones(n_samples), X])

    # 权重矩阵 W = diag(sqrt(cap))
    weights = np.sqrt(np.clip(market_caps, a_min=eps, a_max=None))
    W_diag = weights.reshape(-1, 1)

    # 加权变换: X_w = W^(1/2) * X, y_w = W^(1/2) * y
    # 相当于最小化 sum(w_i * (y_i - X_i*beta)^2)
    # 令 sqrt_w = sqrt(w_i) = cap_i^(1/4)
    sqrt_w = np.sqrt(weights).reshape(-1, 1)
    X_w = X_with_const * sqrt_w
    y_w = y * sqrt_w.ravel()

    # 求解正规方程 (X_w^T X_w) * beta = X_w^T y_w
    try:
        beta, _, _, _ = np.linalg.lstsq(X_w, y_w, rcond=None)
        pred = np.dot(X_with_const, beta)
        residual = y - pred
    except np.linalg.LinAlgError:
        residual = y - np.mean(y)

    return residual

def orthogonalize_feature_group(
    df: pd.DataFrame,
    feature_cols: List[str],
    suffix: str = "_orth"
) -> Tuple[pd.DataFrame, List[str]]:
    """为 DataFrame 中的一组相关因子生成对称正交因子列"""
    df_out = df.copy()
    valid_cols = [c for c in feature_cols if c in df_out.columns]
    if len(valid_cols) < 2:
        return df_out, valid_cols

    X = df_out[valid_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    Z = lowdin_orthogonalize(X)

    new_cols = []
    for i, col in enumerate(valid_cols):
        new_col = f"{col}{suffix}"
        df_out[new_col] = Z[:, i]
        new_cols.append(new_col)

    return df_out, new_cols
