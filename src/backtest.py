"""回测框架 - 模拟真实交易场景"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime


class BacktestEngine:
    """
    回测引擎

    模拟真实交易：
    - 手续费：买入 0.1%，卖出 0.1%（印花税0.05% + 佣金0.05%）
    - 滑点：0.05%
    - 仓位管理：每次最多用总资金的 20%
    - 止损：-5%
    - 止盈：+10%
    """

    def __init__(self, initial_capital=1000000, commission=0.001,
                 slippage=0.0005, max_position_pct=0.2,
                 stop_loss=-0.05, take_profit=0.10):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.max_position_pct = max_position_pct
        self.stop_loss = stop_loss
        self.take_profit = take_profit

        # 状态
        self.capital = initial_capital
        self.positions = {}  # {stock_code: {"shares": n, "entry_price": p, "entry_date": d}}
        self.trades = []
        self.daily_values = []

    def reset(self):
        self.capital = self.initial_capital
        self.positions = {}
        self.trades = []
        self.daily_values = []

    def run(self, df, model, scaler, feature_cols, max_days=60):
        """
        运行回测

        df: 包含 stock_code, trade_date, close_price, target 等字段
        model: 训练好的模型
        scaler: 标准化器
        feature_cols: 特征列表
        max_days: 最多回测多少个交易日（加速）
        """
        self.reset()

        # 按日期排序，只取最近 max_days 天
        df = df.sort_values("trade_date").copy()
        dates = sorted(df["trade_date"].unique())
        if len(dates) > max_days:
            dates = dates[-max_days:]

        print(f"  回测期间: {dates[0]} ~ {dates[-1]} ({len(dates)} 天)")
        print(f"  初始资金: {self.initial_capital:,.0f}")

        # 预计算所有日期的预测概率（一次性 predict）
        all_probs = {}
        for date in dates:
            day_data = df[df["trade_date"] == date]
            if len(day_data) == 0:
                continue
            X = day_data[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
            if scaler is not None and hasattr(scaler, 'transform'):
                X = scaler.transform(X)
            try:
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(X)[:, 1]
                else:
                    import torch
                    X_tensor = torch.FloatTensor(X)
                    if hasattr(model, 'device'):
                        X_tensor = X_tensor.to(model.device)
                    model.eval()
                    with torch.no_grad():
                        probs = model(X_tensor).cpu().numpy()
                all_probs[date] = dict(zip(day_data["stock_code"].values, probs.tolist()))
            except Exception as e:
                # 该日预测失败=回测静默少一天信号，必须可见
                print(f"[backtest] {date} 预测失败，该日按无信号处理: {type(e).__name__}: {e}")
                all_probs[date] = {}

        # 逐日执行
        for date in dates:
            day_data = df[df["trade_date"] == date].copy()
            if len(day_data) == 0:
                continue

            probs = all_probs.get(date, {})

            # 1. 止损止盈
            self._check_stop_loss_take_profit(day_data, date)

            # 2. 卖出信号
            for _, row in day_data.iterrows():
                code = row["stock_code"]
                if code in self.positions:
                    pos = self.positions[code]
                    hold_days = (pd.Timestamp(date) - pd.Timestamp(pos["entry_date"])).days
                    current_price = float(row["close_price"])
                    if hold_days >= 10:
                        self._sell(code, current_price, date, "超时卖出")
                    elif probs.get(code, 0.5) < 0.4:
                        self._sell(code, current_price, date, "弱信号卖出")

            # 3. 买入信号
            for _, row in day_data.iterrows():
                code = row["stock_code"]
                prob = probs.get(code, 0.5)
                if code not in self.positions and prob > 0.6:
                    price = float(row["close_price"])
                    self._buy(code, price, date, prob)

            # 4. 记录
            total_value = self._total_value(day_data)
            self.daily_values.append({
                "date": str(date)[:10],
                "capital": round(self.capital, 2),
                "total_value": round(total_value, 2),
                "n_positions": len(self.positions),
            })

        # 清仓
        if len(df) > 0:
            last_date = df["trade_date"].max()
            last_data = df[df["trade_date"] == last_date]
            for code in list(self.positions.keys()):
                row = last_data[last_data["stock_code"] == code]
                if len(row) > 0:
                    self._sell(code, float(row.iloc[0]["close_price"]), last_date, "回测结束清仓")

        return self._summary()

    def _buy(self, code, price, date, confidence):
        """买入"""
        # 加上滑点
        actual_price = price * (1 + self.slippage)
        # 仓位限制
        position_size = self.capital * self.max_position_pct
        # 手续费
        cost = position_size * self.commission
        total_cost = position_size + cost

        if total_cost > self.capital:
            return

        shares = int(position_size / actual_price)
        if shares <= 0:
            return

        self.capital -= total_cost
        self.positions[code] = {
            "shares": shares,
            "entry_price": actual_price,
            "entry_date": str(date)[:10],
            "confidence": confidence,
        }
        self.trades.append({
            "action": "BUY",
            "stock_code": code,
            "price": round(actual_price, 2),
            "shares": shares,
            "cost": round(total_cost, 2),
            "date": str(date)[:10],
            "confidence": round(confidence, 4),
        })

    def _sell(self, code, price, date, reason=""):
        """卖出"""
        if code not in self.positions:
            return
        pos = self.positions[code]
        # 减去滑点
        actual_price = price * (1 - self.slippage)
        revenue = actual_price * pos["shares"]
        # 手续费（含印花税）
        cost = revenue * self.commission
        net_revenue = revenue - cost

        self.capital += net_revenue
        pnl = net_revenue - pos["shares"] * pos["entry_price"]
        pnl_pct = pnl / (pos["shares"] * pos["entry_price"]) * 100

        self.trades.append({
            "action": "SELL",
            "stock_code": code,
            "price": round(actual_price, 2),
            "shares": pos["shares"],
            "revenue": round(net_revenue, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "date": str(date)[:10],
            "reason": reason,
        })
        del self.positions[code]

    def _check_stop_loss_take_profit(self, day_data, date):
        """检查止损止盈"""
        for code in list(self.positions.keys()):
            pos = self.positions[code]
            row = day_data[day_data["stock_code"] == code]
            if len(row) == 0:
                continue

            current_price = float(row.iloc[0]["close_price"])
            pnl_pct = (current_price - pos["entry_price"]) / pos["entry_price"]

            if pnl_pct <= self.stop_loss:
                self._sell(code, current_price, date, f"止损 ({pnl_pct:.1%})")
            elif pnl_pct >= self.take_profit:
                self._sell(code, current_price, date, f"止盈 ({pnl_pct:.1%})")

    def _total_value(self, day_data):
        """计算总资产"""
        value = self.capital
        for code, pos in self.positions.items():
            row = day_data[day_data["stock_code"] == code]
            if len(row) > 0:
                value += float(row.iloc[0]["close_price"]) * pos["shares"]
            else:
                value += pos["entry_price"] * pos["shares"]
        return value

    def _summary(self):
        """生成回测报告"""
        if not self.daily_values:
            return {"status": "无交易数据"}

        initial = self.initial_capital
        final = self.daily_values[-1]["total_value"]

        # 收益率
        total_return = (final - initial) / initial * 100

        # 年化收益
        n_days = len(self.daily_values)
        annual_return = ((final / initial) ** (252 / max(n_days, 1)) - 1) * 100

        # 最大回撤
        values = [d["total_value"] for d in self.daily_values]
        peak = values[0]
        max_drawdown = 0
        for v in values:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100
            if dd > max_drawdown:
                max_drawdown = dd

        # 夏普比率
        returns = pd.Series(values).pct_change().dropna()
        sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0

        # 胜率
        sell_trades = [t for t in self.trades if t["action"] == "SELL"]
        wins = [t for t in sell_trades if t.get("pnl", 0) > 0]
        win_rate = len(wins) / len(sell_trades) * 100 if sell_trades else 0

        # 盈亏比
        avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
        losses = [t for t in sell_trades if t.get("pnl", 0) <= 0]
        avg_loss = abs(np.mean([t["pnl"] for t in losses])) if losses else 1
        profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        summary = {
            "initial_capital": initial,
            "final_capital": round(final, 2),
            "total_return_pct": round(total_return, 2),
            "annual_return_pct": round(annual_return, 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "sharpe_ratio": round(float(sharpe), 4),
            "total_trades": len(self.trades),
            "sell_trades": len(sell_trades),
            "win_rate_pct": round(win_rate, 2),
            "profit_loss_ratio": round(profit_loss_ratio, 2),
            "avg_win": round(float(avg_win), 2),
            "avg_loss": round(float(avg_loss), 2),
            "daily_values": self.daily_values,
            "trades": self.trades[-20:],  # 最近20笔交易
        }

        # 注入共形风控 95% 分布无关回撤走廊
        try:
            from src.conformal_risk import ConformalRiskEngine
            summary["conformal_risk_corridor"] = ConformalRiskEngine.build_pnl_drawdown_corridor(values, alpha=0.05)
        except Exception:
            summary["conformal_risk_corridor"] = None

        print(f"\n  === 回测报告 ===")
        print(f"  初始资金: {initial:,.0f}")
        print(f"  最终资金: {final:,.0f}")
        print(f"  总收益率: {total_return:.2f}%")
        print(f"  年化收益: {annual_return:.2f}%")
        print(f"  最大回撤: {max_drawdown:.2f}%")
        print(f"  夏普比率: {sharpe:.4f}")
        print(f"  总交易数: {len(self.trades)} (买入{len(self.trades)-len(sell_trades)}次, 卖出{len(sell_trades)}次)")
        print(f"  胜率: {win_rate:.1f}%")
        print(f"  盈亏比: {profit_loss_ratio:.2f}")

        return summary


if __name__ == "__main__":
    print("回测框架模块加载成功")
