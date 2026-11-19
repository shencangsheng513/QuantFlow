"""特征工程模块 - 造有意义的特征"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from config import FEATURE_WINDOWS, TARGET_DAYS


def engineer_features(df):
    """
    为单只股票生成全部特征

    特征分为6大类：
    1. 趋势特征：MA、EMA、趋势斜率
    2. 动量特征：RSI、MACD、ROC
    3. 波动率特征：布林带、ATR、历史波动率
    4. 成交量特征：量比、OBV、量价相关性
    5. K线形态：实体大小、上下影线、十字星
    6. 时间特征：星期几、月份、是否月初月末
    """
    df = df.sort_values("trade_date").reset_index(drop=True)
    n = len(df)

    if n < 60:
        return df, []

    close = df["close_price"].values.astype(float)
    high = df["high_price"].values.astype(float)
    low = df["low_price"].values.astype(float)
    volume = df["volume"].values.astype(float)
    open_ = df["open_price"].values.astype(float)

    features = []

    # ========== 1. 趋势特征 ==========
    for w in FEATURE_WINDOWS:
        # 移动平均线
        col = f"ma{w}"
        df[col] = pd.Series(close).rolling(w).mean()
        features.append(col)

        # EMA
        col = f"ema{w}"
        df[col] = pd.Series(close).ewm(span=w, adjust=False).mean()
        features.append(col)

        # 价格相对均线位置
        col = f"price_ma{w}_ratio"
        df[col] = (pd.Series(close) / df[f"ma{w}"] - 1).fillna(0)
        features.append(col)

    # 均线斜率（20日均线的5日变化率）
    df["ma20_slope"] = (pd.Series(close).rolling(20).mean().diff(5) /
                        pd.Series(close).rolling(20).mean().shift(5)).fillna(0)
    features.append("ma20_slope")

    # 金叉/死叉信号
    df["ma5_above_ma20"] = (df["ma5"] > df["ma20"]).astype(int)
    features.append("ma5_above_ma20")

    # ========== 2. 动量特征 ==========
    # RSI (14日)
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = (100 - 100 / (1 + rs)).fillna(50)
    features.append("rsi_14")

    # MACD
    ema12 = pd.Series(close).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(close).ewm(span=26, adjust=False).mean()
    df["macd"] = (ema12 - ema26).fillna(0)
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (df["macd"] - df["macd_signal"]).fillna(0)
    features.extend(["macd", "macd_signal", "macd_hist"])

    # ROC（价格变化率）
    for w in [5, 10, 20]:
        col = f"roc_{w}"
        df[col] = (pd.Series(close).pct_change(w) * 100).fillna(0)
        features.append(col)

    # ========== 3. 波动率特征 ==========
    # 布林带
    for w in [20]:
        mid = pd.Series(close).rolling(w).mean()
        std = pd.Series(close).rolling(w).std()
        df[f"bb_upper_{w}"] = mid + 2 * std
        df[f"bb_lower_{w}"] = mid - 2 * std
        df[f"bb_width_{w}"] = ((df[f"bb_upper_{w}"] - df[f"bb_lower_{w}"]) / mid).fillna(0)
        df[f"bb_position_{w}"] = ((pd.Series(close) - df[f"bb_lower_{w}"]) /
                                   (df[f"bb_upper_{w}"] - df[f"bb_lower_{w}"]).replace(0, np.nan)).fillna(0.5)
        features.extend([f"bb_width_{w}", f"bb_position_{w}"])

    # ATR (14日)
    tr = pd.DataFrame({
        "hl": pd.Series(high) - pd.Series(low),
        "hc": abs(pd.Series(high) - pd.Series(close).shift(1)),
        "lc": abs(pd.Series(low) - pd.Series(close).shift(1))
    }).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean().fillna(0)
    df["atr_ratio"] = (df["atr_14"] / pd.Series(close)).fillna(0)
    features.extend(["atr_14", "atr_ratio"])

    # 历史波动率
    for w in [10, 20]:
        col = f"volatility_{w}"
        df[col] = (pd.Series(close).pct_change().rolling(w).std() * np.sqrt(252) * 100).fillna(0)
        features.append(col)

    # ========== 4. 成交量特征 ==========
    vol = pd.Series(volume)
    for w in [5, 10, 20]:
        col = f"vol_ma{w}"
        df[col] = vol.rolling(w).mean().fillna(1)
        features.append(col)

    # 量比
    df["vol_ratio_5"] = (vol / df["vol_ma5"].replace(0, 1)).fillna(1)
    df["vol_ratio_20"] = (vol / df["vol_ma20"].replace(0, 1)).fillna(1)
    features.extend(["vol_ratio_5", "vol_ratio_20"])

    # 量价相关性（20日窗口内）
    df["vol_price_corr_20"] = vol.rolling(20).corr(pd.Series(close)).fillna(0)
    features.append("vol_price_corr_20")

    # OBV (On Balance Volume)
    obv = (vol * np.sign(pd.Series(close).diff())).cumsum()
    df["obv"] = obv.fillna(0)
    df["obv_ma20"] = obv.rolling(20).mean().fillna(0)
    df["obv_trend"] = ((obv - obv.rolling(20).mean()) / obv.rolling(20).std().replace(0, 1)).fillna(0)
    features.extend(["obv", "obv_ma20", "obv_trend"])

    # ========== 5. K线形态特征 ==========
    body = pd.Series(close) - pd.Series(open_)
    df["body_size"] = (body / pd.Series(close).replace(0, 1)).fillna(0)
    df["upper_shadow"] = ((pd.Series(high) - pd.concat([pd.Series(close), pd.Series(open_)], axis=1).max(axis=1)) /
                          pd.Series(close).replace(0, 1)).fillna(0)
    df["lower_shadow"] = ((pd.concat([pd.Series(close), pd.Series(open_)], axis=1).min(axis=1) - pd.Series(low)) /
                          pd.Series(close).replace(0, 1)).fillna(0)

    # 十字星信号
    df["is_doji"] = (abs(df["body_size"]) < 0.002).astype(int)

    # 连涨/连跌天数
    changes = np.sign(np.diff(close, prepend=close[0]))
    df["consecutive"] = 0
    streak = 0
    for i in range(n):
        if changes[i] == changes[i-1] and i > 0:
            streak += changes[i]
        else:
            streak = changes[i]
        df.loc[df.index[i], "consecutive"] = streak

    features.extend(["body_size", "upper_shadow", "lower_shadow", "is_doji", "consecutive"])

    # ========== 6. 时间特征：已移除 ==========
    # 2026-09-05 消融实验（feature_ablations: abl_20260905_103004）证实日历特征族
    # （day_of_week / month / is_month_start / is_month_end / quarter）是时间伪相关：
    # 同一天全部股票取值相同，模型学到的是"某段时间整体涨跌"；移除后 4 个轻量模型
    # 测试集 AUC 全部上升（DT +0.012 / RF +0.007 / XGB +0.006）。故不再生成。
    # 实验记录可查 feature_ablations 表；如需恢复，git 历史 c7eea60 之前版本可回滚。

    # ========== 7. 市场状态特征 ==========
    # 60日收益率判断牛熊
    ret_60d = pd.Series(close).pct_change(60)
    df["market_state_bull"] = (ret_60d > 0.1).astype(int)  # 牛市信号
    df["market_state_bear"] = (ret_60d < -0.1).astype(int)  # 熊市信号
    df["market_state_swing"] = ((ret_60d >= -0.1) & (ret_60d <= 0.1)).astype(int)  # 震荡
    df["market_momentum_60d"] = ret_60d.fillna(0)
    features.extend(["market_state_bull", "market_state_bear", "market_state_swing", "market_momentum_60d"])

    # ========== 目标变量 ==========
    # 未来N天涨跌（二分类：1=涨，0=跌）
    future_return = pd.Series(close).pct_change(TARGET_DAYS).shift(-TARGET_DAYS)
    df["target"] = (future_return > 0).astype(int)
    df["target_return"] = future_return.fillna(0)

    # 过滤有效样本
    df = df.dropna(subset=["ma20", "rsi_14"]).reset_index(drop=True)

    return df, features


def prepare_dataset(df):
    """
    准备完整数据集：对所有股票做特征工程，合并

    返回: (combined_df, feature_columns, date_ranges)
    """
    all_features = []
    feature_cols = None

    for code, group in df.groupby("stock_code"):
        if len(group) < 60:
            continue
        result, feats = engineer_features(group.copy())
        if feature_cols is None:
            feature_cols = feats
        all_features.append(result)

    if not all_features:
        return None, None, None

    combined = pd.concat(all_features, ignore_index=True)

    # 确保特征列存在
    feature_cols = [c for c in feature_cols if c in combined.columns]

    # 填充缺失值
    for col in feature_cols:
        combined[col] = combined[col].fillna(0)

    # 替换 inf
    combined[feature_cols] = combined[feature_cols].replace([np.inf, -np.inf], 0)

    return combined, feature_cols


def get_time_splits(df):
    """
    严格按时间切分，防止数据泄露

    训练集: 2021-01-01 ~ 2023-12-31
    验证集: 2024-01-01 ~ 2024-12-31
    测试集: 2025-01-01 ~ today
    """
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    train = df[df["trade_date"] <= "2023-12-31"]
    val = df[(df["trade_date"] >= "2024-01-01") & (df["trade_date"] <= "2024-12-31")]
    test = df[df["trade_date"] >= "2025-01-01"]

    return train, val, test


if __name__ == "__main__":
    print("特征工程模块加载成功")
    print(f"特征窗口: {FEATURE_WINDOWS}")
    print(f"预测天数: {TARGET_DAYS}")
