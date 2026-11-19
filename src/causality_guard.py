"""
时空因果守卫与防泄漏交叉验证 (Causality Guard & Purged K-Fold)
==============================================================
吸收《专业级量化研究手册》第 1、5 模块规范：
1. Point-in-Time 时空因果审计：公告日（Announcement）与策略实际可用时点绝对分离
2. López de Prado 金融交叉验证体系：标签去重（Purging）与样本集封锁（Embargoing）
3. Barra 祖父容忍法则（Grandfathering Rule）：防备股票池进出高频震荡
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, List, Dict, Any, Optional

class CausalityGuard:
    """时空因果防穿透与防泄漏审计器"""

    @staticmethod
    def audit_point_in_time_records(
        records: List[Dict[str, Any]],
        announcement_key: str = "announcement_date",
        period_end_key: str = "period_end_date",
        decision_time_key: str = "decision_time"
    ) -> Dict[str, Any]:
        """
        审计一批时序数据记录是否存在未来数据穿梭 (Future Peeking)
        物理守恒定律：
        period_end_date < announcement_date <= decision_time
        """
        violations = []
        for idx, r in enumerate(records):
            period_end = pd.to_datetime(r.get(period_end_key))
            announcement = pd.to_datetime(r.get(announcement_key))
            decision = pd.to_datetime(r.get(decision_time_key))

            if pd.isna(period_end) or pd.isna(announcement) or pd.isna(decision):
                continue

            if announcement < period_end:
                violations.append({
                    "record_idx": idx,
                    "type": "IMPOSSIBLE_ANNOUNCEMENT_BEFORE_PERIOD_END",
                    "detail": f"公告日 {announcement} 早于报告期结束日 {period_end}"
                })

            if decision < announcement:
                violations.append({
                    "record_idx": idx,
                    "type": "FUTURE_PEEKING_DECISION_BEFORE_ANNOUNCEMENT",
                    "detail": f"决策时点 {decision} 早于外部公告发布时点 {announcement}"
                })

        return {
            "total_audited": len(records),
            "violation_count": len(violations),
            "is_causally_valid": len(violations) == 0,
            "violations": violations[:20]  # 最多返回前20条明细
        }

    @staticmethod
    def purged_time_split(
        df: pd.DataFrame,
        split_date: str,
        target_horizon_days: int = 5,
        embargo_days: int = 2,
        date_col: str = "trade_date"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        带有标签去重 (Purging) 与封锁 (Embargoing) 的严格时间切分
        
        防止前段数据集在边界附近因 shift(-target_horizon) 跨期标签偷看后段数据。
        """
        df_sorted = df.copy()
        df_sorted[date_col] = pd.to_datetime(df_sorted[date_col])
        split_dt = pd.to_datetime(split_date)

        # 训练集截止时点前推 target_horizon_days，剥离重叠持仓期
        purge_cutoff = split_dt - timedelta(days=target_horizon_days)

        # 验证/测试集起始时点后推 embargo_days，形成防穿透缓冲隔离带
        embargo_start = split_dt + timedelta(days=embargo_days)

        train_part = df_sorted[df_sorted[date_col] <= purge_cutoff].copy()
        test_part = df_sorted[df_sorted[date_col] >= embargo_start].copy()

        return train_part, test_part

    @staticmethod
    def apply_grandfather_rule(
        stock_monthly_rank: pd.DataFrame,
        rank_col: str = "market_cap_rank",
        in_threshold: int = 300,
        out_threshold: int = 350,
        tolerance_periods: int = 18
    ) -> pd.DataFrame:
        """
        Barra CNE5 风格股票池 18 个月祖父容忍法则
        
        进池标准：排名 <= in_threshold (如前300名)
        出池标准：只有连续 tolerance_periods 个月排名 > out_threshold (如跌出350名)，才真正移出。
        避免协方差矩阵预测因边界标的频繁闪烁而产生数值震荡。
        """
        df = stock_monthly_rank.copy().sort_values(["stock_code", "month"])
        in_pool_flags = []

        for code, group in df.groupby("stock_code"):
            in_pool = False
            out_count = 0
            for _, row in group.iterrows():
                rank = row[rank_col]
                if not in_pool:
                    if rank <= in_threshold:
                        in_pool = True
                        out_count = 0
                else:
                    if rank > out_threshold:
                        out_count += 1
                        if out_count >= tolerance_periods:
                            in_pool = False
                            out_count = 0
                    else:
                        out_count = 0
                in_pool_flags.append(in_pool)

        df["in_universe"] = in_pool_flags
        return df

    @staticmethod
    def audit_factor_expression_lookahead(formula: str) -> Dict[str, Any]:
        """
        因子数学表达式 Point-in-Time (PIT) 因果前视违规排查
        严格禁止包含正向时间偏移（如 [t+1], shift(-1) 等未隔离跨期引用）
        """
        if not formula or not isinstance(formula, str):
            return {
                "is_passed": False,
                "audit_code": "EMPTY_FORMULA",
                "reason": "因子表达式为空"
            }

        f_lower = formula.lower().replace(" ", "")
        
        # 1. 匹配类似 [t+1], [t+k], (t+k) 的正向偏移
        has_future_bracket = ("[t+" in f_lower) or ("(t+" in f_lower) or ("+t]" in f_lower)
        
        # 2. 匹配 shift(-1), shift(-k) 等未做因果对齐的向前平移
        has_negative_shift = ("shift(-" in f_lower) or (".shift(-" in f_lower)
        
        is_passed = (not has_future_bracket) and (not has_negative_shift)
        audit_code = "PIT_PASS" if is_passed else "PIT_VIOLATION_BLOCKED"
        reason = "通过 PIT 因果时间隔离审计" if is_passed else "检测到非法未来信息前视引用 [t+k] 或未隔离负向 shift"

        return {
            "is_passed": is_passed,
            "audit_code": audit_code,
            "reason": reason,
            "formula": formula
        }

    @staticmethod
    def audit_distribution_normality(data: np.ndarray) -> Dict[str, Any]:
        """
        使用 Anderson-Darling 检验与偏度、峰度审计收益分布正态性与厚尾风险
        """
        from scipy import stats
        clean_data = np.asarray(data, dtype=float)
        clean_data = clean_data[~np.isnan(clean_data)]
        n = len(clean_data)
        if n < 5:
            return {
                "n": n,
                "is_normal": True,
                "ad_stat": 0.0,
                "p_value": 1.0,
                "verdict": "样本量过小，默认跳过"
            }

        try:
            ad_res = stats.anderson(clean_data, dist='norm', method='interpolate')
            ad_p = float(ad_res.pvalue)
            stat = float(ad_res.statistic)
        except (TypeError, AttributeError):
            ad_res = stats.anderson(clean_data, dist='norm')
            stat = float(ad_res.statistic)
            a_star = stat * (1.0 + 0.75 / n + 2.25 / (n * n))
            if a_star >= 0.60:
                ad_p = float(np.exp(1.2937 - 5.709 * a_star + 0.0186 * (a_star ** 2)))
            else:
                ad_p = 0.05

        is_normal = bool(ad_p > 0.05)
        skew = float(stats.skew(clean_data))
        kurt = float(stats.kurtosis(clean_data))

        return {
            "n": n,
            "is_normal": is_normal,
            "ad_stat": round(stat, 4),
            "p_value": round(ad_p, 4),
            "skewness": round(skew, 4),
            "kurtosis": round(kurt, 4),
            "verdict": "正态分布" if is_normal else "非正态厚尾 (建议引入共形预测 CQR 风控)"
        }
