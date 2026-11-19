r"""流水线执行记录：让"卡在第几步、每步多久、产出了多少行"可查询。

对应平台建议二（workflow 可观测）的落地：
daily_pipeline 十个阶段此前只有 stdout，应用一关日志就没了。
本模块提供 PipelineTracker，把每步的耗时 / 状态 / 说明写进 pipeline_runs 表。

规约：
- 新表，不动现有逻辑；tracker 自身任何异常都不允许弄挂流水线（全部吞掉打印警告）。
- 软失败（print ERROR 后 return）在 daily_pipeline 里改为 raise RuntimeError，
  step() 上下文记 fail 后原样抛出——失败必须留痕，不留静默失败。
"""
import sys
import os
import time
import traceback
from contextlib import contextmanager
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymysql
from config import MYSQL_CONFIG


def _connect():
    return pymysql.connect(**MYSQL_CONFIG)


def init_pipeline_table():
    conn = _connect()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            run_id VARCHAR(50) NOT NULL,
            step VARCHAR(50) NOT NULL,
            status VARCHAR(20) NOT NULL DEFAULT 'running',
            detail TEXT,
            duration_sec DECIMAL(10,2),
            started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            finished_at DATETIME NULL
        )
    """)
    conn.commit()
    cur.close()
    conn.close()


class PipelineTracker:
    """流水线执行记录器。用法：

        tracker = PipelineTracker()
        with tracker.step("1.数据抓取"):
            ...原逻辑...

    step 内 raise → 记 fail + 原样抛出；正常退出 → 记 ok + 耗时。
    """

    def __init__(self, run_id=None):
        init_pipeline_table()
        self.run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    def _write(self, sql, args):
        """写库失败只打印，不允许拖挂流水线。"""
        try:
            conn = _connect()
            cur = conn.cursor()
            cur.execute(sql, args)
            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            print(f"  [tracker] 写执行记录失败: {e}")

    @contextmanager
    def step(self, name, detail=""):
        """with 用法（外部通用）。daily_pipeline 用 begin/end 显式调用，避免大改缩进。"""
        self.begin(name, detail)
        t0 = time.time()
        try:
            yield self
        except Exception as e:
            self.fail(name, e, time.time() - t0)
            raise
        else:
            self.end(name, time.time() - t0)

    def begin(self, name, detail=""):
        self._write("""
            INSERT INTO pipeline_runs (run_id, step, status, detail, started_at)
            VALUES (%s, %s, 'running', %s, NOW())
        """, (self.run_id, name, detail))

    def end(self, name, duration_sec=None):
        self._write("""
            UPDATE pipeline_runs
            SET status = 'ok', duration_sec = %s, finished_at = NOW()
            WHERE run_id = %s AND step = %s AND status = 'running'
        """, (round(duration_sec, 2) if duration_sec is not None else None,
              self.run_id, name))

    def fail(self, name, err, duration_sec=None):
        self._write("""
            UPDATE pipeline_runs
            SET status = 'fail', detail = %s, duration_sec = %s, finished_at = NOW()
            WHERE run_id = %s AND step = %s AND status = 'running'
        """, (f"{type(err).__name__}: {err}",
              round(duration_sec, 2) if duration_sec is not None else None,
              self.run_id, name))

    def fail_running(self):
        """兜底：把该 run 里所有还挂着 running 的步骤标记为 fail。"""
        self._write("""
            UPDATE pipeline_runs
            SET status = 'fail', detail = '流水线异常中断', finished_at = NOW()
            WHERE run_id = %s AND status = 'running'
        """, (self.run_id,))

    def set_detail(self, name, detail):
        """补充步骤产出行数等信息（步骤进行中或结束后调用均可）。"""
        self._write("""
            UPDATE pipeline_runs SET detail = %s
            WHERE run_id = %s AND step = %s
        """, (detail, self.run_id, name))


def get_recent_runs(limit_runs=3):
    """最近 N 次执行的步骤记录（老 run 在前，便于按顺序阅读）"""
    conn = _connect()
    cur = conn.cursor(pymysql.cursors.DictCursor)
    cur.execute("""
        SELECT DISTINCT run_id FROM pipeline_runs ORDER BY run_id DESC LIMIT %s
    """, (limit_runs,))
    run_ids = [r["run_id"] for r in cur.fetchall()]
    out = []
    for rid in reversed(run_ids):
        cur.execute("""
            SELECT run_id, step, status, detail, duration_sec, started_at, finished_at
            FROM pipeline_runs WHERE run_id = %s ORDER BY id
        """, (rid,))
        out.append({"run_id": rid, "steps": cur.fetchall()})
    cur.close()
    conn.close()
    return out


if __name__ == "__main__":
    init_pipeline_table()
    print("pipeline_runs 表初始化完成")
