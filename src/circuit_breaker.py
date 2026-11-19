"""
SRE 投后风控与三级净值熔断状态机 (Circuit Breaker State Machine)
=============================================================
吸收《专业级量化研究手册》第 8 模块 SRE 可靠性工程规范：
1. 三级状态机：NORMAL(正常交易) -> WARNING(预警减仓) -> HALTED(熔断锁定)
2. 滞后回滞（Hysteresis）：避免在风控临界阈值反复震荡颠簸
3. 硬熔断状态安全闭锁与人工解锁审计
"""

import time
from datetime import datetime
from typing import Dict, Any, Optional

class CircuitBreakerStateMachine:
    """带滞后回滞的三级风控熔断状态机"""

    STATE_NORMAL = "NORMAL"
    STATE_WARNING = "WARNING"
    STATE_HALTED = "HALTED"

    def __init__(
        self,
        warn_drawdown: float = 0.02,     # 2% 当日回撤进入预警
        halt_drawdown: float = 0.04,     # 4% 当日回撤触发硬熔断
        warn_drift: float = 0.03,        # 3% 跟踪误差漂移进入预警
        halt_drift: float = 0.05,        # 5% 跟踪误差漂移触发硬熔断
        recovery_drawdown: float = 0.01, # 降回 1% 且保持稳定才解除预警（回滞设计）
        recovery_patience_periods: int = 2 # 必须连续 N 期安全才解除预警
    ):
        self.warn_drawdown = warn_drawdown
        self.halt_drawdown = halt_drawdown
        self.warn_drift = warn_drift
        self.halt_drift = halt_drift
        self.recovery_drawdown = recovery_drawdown
        self.recovery_patience_periods = recovery_patience_periods

        self.current_state = self.STATE_NORMAL
        self.position_multiplier = 1.0  # 仓位系数：1.0 满仓，0.7 降仓，0.0 锁定清空
        self.consecutive_recovery_count = 0
        self.state_history = []
        self.halt_reason: Optional[str] = None
        self.halt_time: Optional[datetime] = None

    def evaluate_risk(
        self,
        current_drawdown: float,
        tracking_error_drift: float,
        additional_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        评估当前风险指标并推进状态机
        """
        now = datetime.now()
        prev_state = self.current_state

        # 若已处于硬熔断状态，必须由外部管理接口显式解锁，不自动恢复
        if self.current_state == self.STATE_HALTED:
            return {
                "state": self.STATE_HALTED,
                "position_multiplier": 0.0,
                "status_changed": False,
                "message": f"系统处于硬熔断状态（原因: {self.halt_reason}），已闭锁交易",
                "halt_time": self.halt_time.isoformat() if self.halt_time else None
            }

        # 检查是否触发硬熔断
        if current_drawdown >= self.halt_drawdown or tracking_error_drift >= self.halt_drift:
            self.current_state = self.STATE_HALTED
            self.position_multiplier = 0.0
            self.halt_time = now
            self.consecutive_recovery_count = 0
            reason = []
            if current_drawdown >= self.halt_drawdown:
                reason.append(f"当日回撤 {current_drawdown:.2%} 达到熔断上限 {self.halt_drawdown:.2%}")
            if tracking_error_drift >= self.halt_drift:
                reason.append(f"跟踪误差漂移 {tracking_error_drift:.2%} 达到熔断上限 {self.halt_drift:.2%}")
            self.halt_reason = " | ".join(reason)

        # 检查是否触发预警减仓
        elif current_drawdown >= self.warn_drawdown or tracking_error_drift >= self.warn_drift:
            self.current_state = self.STATE_WARNING
            self.position_multiplier = 0.7  # 主动削减 30% 风险敞口
            self.consecutive_recovery_count = 0

        # 检查是否满足滞后回滞恢复
        elif self.current_state == self.STATE_WARNING:
            if current_drawdown <= self.recovery_drawdown and tracking_error_drift < self.warn_drift:
                self.consecutive_recovery_count += 1
                if self.consecutive_recovery_count >= self.recovery_patience_periods:
                    self.current_state = self.STATE_NORMAL
                    self.position_multiplier = 1.0
                    self.consecutive_recovery_count = 0
            else:
                self.consecutive_recovery_count = 0

        status_changed = (self.current_state != prev_state)
        event_record = {
            "timestamp": now.isoformat(),
            "prev_state": prev_state,
            "new_state": self.current_state,
            "drawdown": current_drawdown,
            "drift": tracking_error_drift,
            "position_multiplier": self.position_multiplier,
            "recovery_count": self.consecutive_recovery_count,
            "info": additional_info or {}
        }
        self.state_history.append(event_record)

        return {
            "state": self.current_state,
            "position_multiplier": self.position_multiplier,
            "status_changed": status_changed,
            "prev_state": prev_state,
            "halt_reason": self.halt_reason if self.current_state == self.STATE_HALTED else None,
            "recovery_progress": f"{self.consecutive_recovery_count}/{self.recovery_patience_periods}"
        }

    def to_dict(self) -> Dict[str, Any]:
        """序列化状态机供持久化或 API 暴露"""
        return {
            "current_state": self.current_state,
            "position_multiplier": self.position_multiplier,
            "consecutive_recovery_count": self.consecutive_recovery_count,
            "halt_reason": self.halt_reason,
            "halt_time": self.halt_time.isoformat() if self.halt_time else None,
            "thresholds": {
                "warn_drawdown": self.warn_drawdown,
                "halt_drawdown": self.halt_drawdown,
                "warn_drift": self.warn_drift,
                "halt_drift": self.halt_drift,
                "recovery_drawdown": self.recovery_drawdown,
                "recovery_patience_periods": self.recovery_patience_periods
            }
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CircuitBreakerStateMachine":
        """从字典还原状态机"""
        th = data.get("thresholds", {})
        inst = cls(
            warn_drawdown=th.get("warn_drawdown", 0.02),
            halt_drawdown=th.get("halt_drawdown", 0.04),
            warn_drift=th.get("warn_drift", 0.03),
            halt_drift=th.get("halt_drift", 0.05),
            recovery_drawdown=th.get("recovery_drawdown", 0.01),
            recovery_patience_periods=th.get("recovery_patience_periods", 2)
        )
        inst.current_state = data.get("current_state", cls.STATE_NORMAL)
        inst.position_multiplier = float(data.get("position_multiplier", 1.0))
        inst.consecutive_recovery_count = int(data.get("consecutive_recovery_count", 0))
        inst.halt_reason = data.get("halt_reason")
        ht = data.get("halt_time")
        inst.halt_time = datetime.fromisoformat(ht) if ht else None
        return inst

    def manual_reset(self, operator: str, memo: str) -> Dict[str, Any]:
        """人工审核确认后解除熔断"""
        now = datetime.now()
        old_state = self.current_state
        self.current_state = self.STATE_NORMAL
        self.position_multiplier = 1.0
        self.halt_reason = None
        self.halt_time = None

        reset_event = {
            "timestamp": now.isoformat(),
            "type": "MANUAL_RESET",
            "operator": operator,
            "memo": memo,
            "from_state": old_state,
            "to_state": self.STATE_NORMAL
        }
        self.state_history.append(reset_event)
        return {"ok": True, "state": self.STATE_NORMAL, "operator": operator, "time": now.isoformat()}
