"""
流水线调度器与看门狗 (Pipeline Scheduler & Watchdog)
===================================================
解决 quant-platform 缺少常驻触发器的问题。
支持：
1. 单实例并发互斥锁（防止重复跑流水线）
2. 交易日定时触发与间隔触发
3. 流水线执行监控与结果回调
"""

import sys
import os
import time
import threading
from datetime import datetime, time as dtime
from typing import Optional, Callable, Dict, Any

from config import BASE_DIR, LOGS_DIR

class PipelineScheduler:
    """流水线调度控制器"""

    def __init__(self, target_hour: int = 15, target_minute: int = 30):
        self.target_time = dtime(target_hour, target_minute)
        self._lock = threading.Lock()
        self._is_running = False
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self.last_run_time: Optional[datetime] = None
        self.last_status: str = "IDLE"

    def is_busy(self) -> bool:
        """检查流水线是否正在运行"""
        return self._is_running

    def trigger_now(self, skip_fetch: bool = False, callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """立即触发一次流水线执行（非阻塞启动或互斥阻断）"""
        if not self._lock.acquire(blocking=False):
            return {"ok": False, "status": "BUSY", "message": "流水线当前正在执行中，已互斥跳过"}

        self._is_running = True
        self.last_status = "RUNNING"

        def _execute():
            res = {"ok": False, "error": None}
            try:
                from src.daily_pipeline import run_full_pipeline
                output = run_full_pipeline(skip_fetch=skip_fetch)
                res = {"ok": True, "output": output}
                self.last_status = "SUCCESS"
            except Exception as e:
                res = {"ok": False, "error": str(e)}
                self.last_status = f"FAILED: {e}"
            finally:
                self.last_run_time = datetime.now()
                self._is_running = False
                self._lock.release()
                if callback:
                    try:
                        callback(res)
                    except Exception as cb_err:
                        print(f"[Scheduler Callback Error]: {cb_err}")

        worker = threading.Thread(target=_execute, daemon=True)
        worker.start()
        return {"ok": True, "status": "TRIGGERED", "skip_fetch": skip_fetch}

    def start_scheduler_loop(self, poll_interval_seconds: int = 30, callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        """启动后台定时轮询线程"""
        if self._worker_thread and self._worker_thread.is_alive():
            return

        self._stop_event.clear()

        def _loop():
            last_checked_date = None
            while not self._stop_event.is_set():
                now = datetime.now()
                today = now.date()

                # 工作日且到达设定时点 (如 15:30 收盘后)
                # 0=Monday, 4=Friday
                is_weekday = now.weekday() < 5
                is_time_to_run = now.time() >= self.target_time and last_checked_date != today

                if is_weekday and is_time_to_run:
                    last_checked_date = today
                    self.trigger_now(skip_fetch=False, callback=callback)

                # 休眠等待下一次轮询
                self._stop_event.wait(poll_interval_seconds)

        self._worker_thread = threading.Thread(target=_loop, daemon=True)
        self._worker_thread.start()

    def get_status_dict(self) -> Dict[str, Any]:
        """获取当前调度器运行状态详情"""
        return {
            "ok": True,
            "is_busy": self._is_running,
            "last_status": self.last_status,
            "last_run_time": self.last_run_time.strftime("%Y-%m-%d %H:%M:%S") if self.last_run_time else None,
            "target_time": self.target_time.strftime("%H:%M"),
            "poll_thread_alive": self._worker_thread.is_alive() if self._worker_thread else False
        }


# 全局默认单例调度器 (每日 15:30 收盘后自动化执行)
global_scheduler = PipelineScheduler(target_hour=15, target_minute=30)

