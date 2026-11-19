"""模型身份守卫（REQ-20260925-069）。

钉住三件本仓曾经做错、且**会改生产状态**的事：

1. `save_model_version` 的版本号只到秒，而流水线一次连调 6 遍 → 同一个版本号 +
   同一个 pkl 路径被写 6 次。现网实测：`v20260905_114026` 6 行记录共用 1 个文件，
   里面装的是 StockTransformer，另外 5 行的"模型文件"是别人的权重。
2. `approve_model` / `reject_model` 按 version UPDATE → 点一次"批准决策树"
   把另外 5 个从没被评估过的权重一起置成 active。
3. 「没有线上模型」的四种真相（没跑过 / 全是 pending / 批了没激活 / active 行的文件不在）
   塌成同一个 404，看板再 `catch(e){}` 空吞 → 读者把"查不了"读成"没有"。

跑法：`python -m unittest tests.test_model_identity -v`
**全程不写真库**：写路径一律假连接 + 临时目录；真库那一条（TestLiveAgreement）只读。
"""

import io
import json
import os
import pickle
import re
import shutil
import sys
import tempfile
import unittest
from datetime import datetime as real_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import pymysql
    from src import model_manager as mm
    import src.web_app as wa
except Exception as e:  # 环境不全（缺依赖 / 缺 .env）时报错，不许静默跳过
    mm = None
    wa = None
    IMPORT_ERROR = e
else:
    IMPORT_ERROR = None

needs_import = unittest.skipIf(mm is None, f"导入失败：{IMPORT_ERROR!r}")


# ============================ 假连接：只记不写 ============================

class FakeCursor:
    def __init__(self, conn, dict_mode=False):
        self.conn = conn
        self.dict_mode = dict_mode
        self._rows = []

    def execute(self, sql, params=None):
        flat = " ".join(str(sql).split())
        self.conn.log.append((flat, params))
        self._rows = list(self.conn.answer(flat, params) or [])

    def _out(self, row):
        if self.dict_mode:
            return row
        return tuple(row.values())

    def fetchone(self):
        return self._out(self._rows[0]) if self._rows else None

    def fetchall(self):
        return [self._out(r) for r in self._rows]

    def close(self):
        pass


class FakeConn:
    """`answer(sql, params) -> [dict, ...]`；行一律按 dict 给，位置游标自动转 tuple。"""

    def __init__(self, answer):
        self.answer = answer
        self.log = []
        self.commits = 0
        self.closed = 0

    def cursor(self, klass=None):
        return FakeCursor(self, dict_mode=klass is not None)

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed += 1


def route(*pairs):
    """按 SQL 里的关键字挑一行返回；最后必须命中，否则抛错（防"测了个没跑到的分支"）。"""
    def _answer(sql, params):
        for pat, val in pairs:
            if re.search(pat, sql):
                return val(params) if callable(val) else val
        raise AssertionError(f"假连接没料到这条 SQL：{sql}")
    return _answer


class FakePymysqlError(pymysql.MySQLError):
    """造"数据库不可用"这一档用的异常（真连不上时 pymysql 给的就是它的子类）。"""


# 记一次真引用：本文件到处把 pymysql.connect 换成替身，活体闸要能认出泄漏
_REAL_CONNECT = pymysql.connect if pymysql is not None else None


# ============================ 1. 版本号取唯一 ============================

@needs_import
class TestFreeVersion(unittest.TestCase):
    """_free_version 必须同时看库和磁盘：只看一个都会覆盖。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qp_versions_")
        self.conns = []

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _patch(self, taken):
        """taken: 库里已存在的版本号集合"""
        def conn_factory(**kw):
            c = FakeConn(route(
                (r"COUNT\(\*\) FROM model_versions WHERE version",
                 lambda p: [{"n": 1 if p[0] in taken else 0}]),
            ))
            self.conns.append(c)
            return c
        return conn_factory

    def _free(self, taken, files=(), base="v20260925_101010"):
        for f in files:
            Path(self.dir, f + ".pkl").write_bytes(b"x")
        orig = mm.pymysql.connect
        mm.pymysql.connect = self._patch(taken)
        try:
            return mm._free_version(self.dir, base)
        finally:
            mm.pymysql.connect = orig

    def test_free_base_used_as_is(self):
        self.assertEqual("v20260925_101010", self._free(taken=set()))

    def test_db_taken_bumps_suffix(self):
        self.assertEqual("v20260925_101010_2", self._free(taken={"v20260925_101010"}))

    def test_orphan_file_alone_bumps_suffix(self):
        """库里没登记、但磁盘上有同名 pkl（孤儿文件）→ 不许把那个文件覆盖掉。"""
        self.assertEqual("v20260925_101010_2",
                         self._free(taken=set(), files={"v20260925_101010"}))

    def test_both_sources_checked_every_round(self):
        """库占了 base/base_2、磁盘占了 base_3 → 必须走到 _4，两边都让开。"""
        self.assertEqual("v20260925_101010_4", self._free(
            taken={"v20260925_101010", "v20260925_101010_2"},
            files={"v20260925_101010_3"}))

    def test_connection_closed(self):
        self._free(taken=set())
        self.assertTrue(self.conns and all(c.closed for c in self.conns),
                        "_free_version 没关连接，长跑流水线会漏连接")


# ============================ 2. 同秒两次保存不互相覆盖 ============================

class _Series:
    def __init__(self, dates):
        self.dates = dates

    def min(self):
        return min(self.dates)

    def max(self):
        return max(self.dates)


class _DF:
    def __init__(self, n=100):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        return _Series([real_datetime(2026, 1, 1), real_datetime(2026, 9, 1)])


@needs_import
class TestSameSecondSaveNoOverwrite(unittest.TestCase):
    """本 REQ 的核心行为闸：同秒连训 6 个模型，一个都不许被覆盖。

    旧代码在这里给出 6 个相同 version + 1 个 pkl 文件，后一次 open("wb") 吃掉前一次。
    这条测试**不查字符串、查文件里装的是谁**：把每个 payload LOAD 回来验身份。
    """

    class FrozenDateTime:
        """datetime.now() 冻在同一秒——事故的前提在测试里造出来，而不是等它再发生。"""

        @staticmethod
        def now():
            return real_datetime(2026, 9, 25, 10, 10, 10)

        @staticmethod
        def strftime(*a, **k):
            raise AssertionError("不该直接 datetime.strftime")

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qp_samesec_")
        self.inserts = []
        self.conns = []

        def conn_factory(**kw):
            def answer(sql, params):
                if "INSERT INTO model_versions" in sql:
                    self.inserts.append(params)
                    return []
                if re.search(r"COUNT\(\*\) FROM model_versions WHERE version", sql):
                    used = {p[0] for p in self.inserts}
                    return [{"n": 1 if params[0] in used else 0}]
                return []
            c = FakeConn(answer)
            self.conns.append(c)
            return c

        self._orig = (mm.pymysql.connect, mm.datetime, mm.init_model_table, mm.MODELS_DIR)
        mm.pymysql.connect = conn_factory
        mm.datetime = self.FrozenDateTime
        mm.init_model_table = lambda: None
        mm.MODELS_DIR = self.dir

    def tearDown(self):
        (mm.pymysql.connect, mm.datetime, mm.init_model_table, mm.MODELS_DIR) = self._orig
        shutil.rmtree(self.dir, ignore_errors=True)

    def _save(self, name, tag):
        return mm.save_model_version(
            model_obj=tag, scaler=None, feature_cols=["a", "b"],
            results={"name": name, "model_type": name,
                     "test": {"accuracy": 0.6, "precision": 0.5, "recall": 0.5,
                              "f1": 0.5, "auc": 0.61}, "params": {}},
            train_df=_DF(), val_df=_DF(50), test_df=_DF(40), notes=name)

    def test_two_saves_in_one_second_keep_both_models(self):
        v1 = self._save("决策树", "TREE")
        v2 = self._save("随机森林", "FOREST")
        self.assertNotEqual(v1, v2, f"同秒两次保存拿到同一个版本号 {v1}")

        files = sorted(f for f in os.listdir(self.dir) if f.endswith(".pkl"))
        self.assertEqual(2, len(files), f"磁盘上只剩 {files}，另一个被覆盖了")

        # 关键：每个文件里装的必须是它自己那个模型，不是"最后一个赢者"
        by_version = {}
        for f in files:
            with open(os.path.join(self.dir, f), "rb") as fh:
                payload = pickle.load(fh)
            by_version[payload["version"]] = payload["model"]
        self.assertEqual("TREE", by_version[v1], f"{v1} 的 pkl 里装的是别人的权重")
        self.assertEqual("FOREST", by_version[v2], f"{v2} 的 pkl 里装的是别人的权重")

        self.assertEqual(2, len(self.inserts))
        self.assertEqual(2, len({p[0] for p in self.inserts}), "两行记录写的是同一个版本号")

    def test_six_saves_like_the_real_pipeline(self):
        """流水线 Phase 6 实际调 6 次（最优 + 5 备选）：6 行 6 个文件，一个不塌。"""
        names = ["逻辑回归", "决策树", "随机森林", "XGBoost", "LSTM", "Transformer"]
        versions = [self._save(n, n) for n in names]
        self.assertEqual(6, len(set(versions)), f"版本号又撞了：{versions}")
        files = [f for f in os.listdir(self.dir) if f.endswith(".pkl")]
        self.assertEqual(6, len(files), f"只留下 {len(files)} 个文件")
        for v, n in zip(versions, names):
            with open(os.path.join(self.dir, f"{v}.pkl"), "rb") as fh:
                self.assertEqual(n, pickle.load(fh)["model"], f"{v} 里不是 {n}")


# ============================ 3. 审批只碰一条 ============================

@needs_import
class TestApprovalTargetsOneRow(unittest.TestCase):
    """撞号版本上：批准/驳回必须失败并点名，绝不"取第一个"、绝不 UPDATE 一批。"""

    ROWS = [
        {"id": 11, "version": "v20260905_114026", "model_name": "决策树", "status": "pending"},
        {"id": 12, "version": "v20260905_114026", "model_name": "随机森林", "status": "pending"},
        {"id": 13, "version": "v20260905_114026", "model_name": "XGBoost", "status": "pending"},
    ]
    UNIQUE = [{"id": 41, "version": "v20260925_101010", "model_name": "随机森林",
               "status": "pending"}]

    def setUp(self):
        self.conns = []

    def _patch(self, rows):
        def conn_factory(**kw):
            def answer(sql, params):
                if "WHERE id = %s" in sql and sql.startswith("SELECT"):
                    return [r for r in rows if r["id"] == params[0]]
                if sql.startswith("SELECT id, version") and "WHERE version = %s" in sql:
                    return [r for r in rows if r["version"] == params[0]]
                return []      # UPDATE / INSERT 只记不改
            c = FakeConn(answer)
            self.conns.append(c)
            return c
        self._orig = mm.pymysql.connect
        mm.pymysql.connect = conn_factory

    def tearDown(self):
        mm.pymysql.connect = self._orig

    def _writes(self):
        return [(s, p) for c in self.conns for (s, p) in c.log if s.startswith("UPDATE")]

    def test_ambiguous_version_raises_and_touches_nothing(self):
        self._patch(self.ROWS)
        with self.assertRaises(ValueError) as cm:
            mm.approve_model("v20260905_114026")
        msg = str(cm.exception)
        self.assertIn("对应 3 行", msg)
        for r in self.ROWS:
            self.assertIn(f"#{r['id']}={r['model_name']}", msg, f"没点名 {r}")
        self.assertIn("id", msg, "没告诉调用方该怎么改")
        self.assertEqual([], self._writes(), f"歧义版本上还是写出了 UPDATE：{self._writes()}")

    def test_approve_by_id_updates_exactly_that_id(self):
        self._patch(self.ROWS)
        hit = mm.approve_model("", row_id=12)
        self.assertEqual(12, hit)
        ups = [p for s, p in self._writes() if "WHERE id = %s" in s]
        self.assertEqual([(12,)], ups, f"按 id 批准却改了别的：{self._writes()}")
        # 没有任何一条 UPDATE 按 version 定位（回归即事故重演）
        self.assertFalse([1 for s, _ in self._writes() if re.search(r"UPDATE .*WHERE version", s)],
                         "还有 UPDATE 按 version 定位 = 一次改一批")

    def test_approval_log_names_the_row_not_just_the_version(self):
        self._patch(self.ROWS)
        mm.reject_model("", reason="AUC 不够", row_id=12)
        logs = [(s, p) for c in self.conns for (s, p) in c.log
                if s.startswith("INSERT INTO model_approvals")]
        self.assertEqual(1, len(logs))
        _, params = logs[0]
        self.assertIn("id=12", params[2])
        self.assertIn("随机森林", params[2])

    def test_unique_version_still_works(self):
        """反向对照：非歧版本号（新训练的那些）按 version 批准行为不变，不许收紧过头。"""
        self._patch(self.UNIQUE)
        hit = mm.approve_model("v20260925_101010", notes="看板")
        self.assertEqual(41, hit)
        self.assertEqual([(41,)], [p for s, p in self._writes() if "WHERE id = %s" in s])

    def test_unknown_id_raises_without_writing(self):
        self._patch(self.ROWS)
        with self.assertRaises(ValueError) as cm:
            mm.reject_model("", row_id=999)
        self.assertIn("999", str(cm.exception))
        self.assertEqual([], self._writes())

    def test_rejected_row_cannot_be_approved(self):
        rows = [dict(self.UNIQUE[0], status="rejected")]
        self._patch(rows)
        with self.assertRaises(ValueError) as cm:
            mm.approve_model("", row_id=41)
        self.assertIn("驳回", str(cm.exception))
        self.assertEqual([], self._writes())


# ============================ 4. 线上模型六态 ============================

@needs_import
class TestActiveModelSixStates(unittest.TestCase):
    """active_model_state 必须把四种"没有"分开命名，并把分母一起带出去。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="qp_active_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _patch(self, total=31, approved=0, active=0, row=None, version_rows=1):
        def conn_factory(**kw):
            def answer(sql, params):
                # 从最具体到最宽：这几条 SQL 互相是子串，顺序错就把分母当成了计数
                if "WHERE version = %s" in sql:
                    return [{"n": version_rows}]
                if sql.startswith("SELECT * FROM model_versions"):
                    return [row] if row else []
                if "COUNT(*) n FROM model_versions" in sql:
                    if "is_active = TRUE" in sql:
                        return [{"n": active}]
                    if "status = 'approved'" in sql:
                        return [{"n": approved}]
                    return [{"n": total}]
                raise AssertionError(sql)
            return FakeConn(answer)
        self.addCleanup(setattr, mm.pymysql, "connect", mm.pymysql.connect)
        mm.pymysql.connect = conn_factory

    def _row(self, path):
        return {"id": 7, "version": "v1", "model_name": "m", "model_path": path,
                "status": "approved", "is_active": 1, "created_at": None}

    def test_no_rows(self):
        self._patch(total=0)
        state, info, data = mm.active_model_state()
        self.assertEqual("no_rows", state)

    def test_none_approved_carries_denominator(self):
        self._patch(total=31, approved=0)
        state, info, _ = mm.active_model_state()
        self.assertEqual("none_approved", state)
        self.assertEqual({"total_rows": 31, "approved": 0}, info)

    def test_approved_not_active(self):
        self._patch(total=31, approved=3, active=0)
        state, info, _ = mm.active_model_state()
        self.assertEqual("approved_not_active", state)
        self.assertEqual(3, info["approved"])

    def test_active_file_missing(self):
        self._patch(total=31, approved=1, active=1,
                    row=self._row(os.path.join(self.dir, "nope.pkl")))
        state, info, _ = mm.active_model_state()
        self.assertEqual("active_file_missing", state)
        self.assertEqual(7, info["id"], "故障态必须带记录身份，界面上要能指回那一行")

    def test_active_unreadable(self):
        bad = os.path.join(self.dir, "bad.pkl")
        with open(bad, "wb") as f:
            f.write(b"not a pickle at all")
        self._patch(total=31, approved=1, active=1, row=self._row(bad))
        state, info, _ = mm.active_model_state()
        self.assertEqual("active_unreadable", state)
        self.assertIn("load_error", info)

    def test_active_ok_with_row_counts(self):
        good = os.path.join(self.dir, "ok.pkl")
        with open(good, "wb") as f:
            pickle.dump({"model": "TREE", "version": "v1"}, f)
        self._patch(total=31, approved=2, active=2, row=self._row(good), version_rows=6)
        state, info, data = mm.active_model_state()
        self.assertEqual("active", state)
        self.assertEqual(6, info["version_rows"])
        self.assertEqual(2, info["active_rows"])
        self.assertEqual("TREE", data["model"])

    def test_docstring_states_are_the_ones_returned(self):
        """文档承诺几个态，代码就得能给出几个：少了就是有人删态不改文档。"""
        src = io.StringIO()
        import inspect
        body = inspect.getsource(mm.active_model_state)
        for s in ["no_rows", "none_approved", "approved_not_active",
                  "active_file_missing", "active_unreadable", '"active"']:
            self.assertIn(s, body, f"active_model_state 里少了 {s} 这一态")
        del src


# ============================ 5. 接口层不许说谎 ============================

@needs_import
class TestApiHonesty(unittest.TestCase):
    """test_client 进程内打接口：断言的是**给前端的那句话**，不是内部返回值。"""

    def setUp(self):
        self.client = wa.app.test_client()
        self._orig = {}
        self._orig_key = wa.WRITE_API_KEY

    def _patch(self, **names):
        for k, v in names.items():
            self._orig[k] = getattr(wa, k)
            setattr(wa, k, v)

    def tearDown(self):
        for k, v in self._orig.items():
            setattr(wa, k, v)
        self._orig = {}
        wa.WRITE_API_KEY = self._orig_key

    @staticmethod
    def _boom(*a, **kw):
        raise FakePymysqlError(2003, "Can't connect to MySQL server")

    def test_all_five_absent_states_say_different_things(self):
        """五种"没有"从接口层各走一遍：话必须五样，且都不许抛栈。

        前三个是本轮改的动机，后两个（no_rows / active_unreadable）不驱动一遍
        就没人知道它们塌没塌——变异驱动就是在这里发现 no_rows 那档会 500 的。
        """
        cases = {
            "no_rows": (None, "模型台账是空的"),
            "none_approved": ({"total_rows": 31, "approved": 0},
                              "全是待审批"),
            "approved_not_active": ({"total_rows": 31, "approved": 3, "active_rows": 0},
                                    "已批准"),
            "active_file_missing": ({"id": 7, "version": "v1", "model_path": "models/x.pkl"},
                                    "模型文件不在"),
            "active_unreadable": ({"id": 8, "version": "v2",
                                   "load_error": "UnpicklingError: bad magic"},
                                  "读不出来"),
        }
        seen = []
        for state, (info, needle) in cases.items():
            self._patch(active_model_state=lambda s=state, i=info: (s, i, None))
            r = self.client.get("/api/active")
            self.assertEqual(404, r.status_code, f"{state} 不该是 200（拿到 {r.status_code}）")
            body = r.get_json()
            self.assertEqual(state, body["state"])
            self.assertIn(needle, body["error"], f"{state} 那句话里没点它自己的名")
            seen.append(body["error"])
        self.assertEqual(len(cases), len(set(seen)), f"缺席态塌成同一句话：{seen}")

    def test_active_db_down_is_503_not_404(self):
        """「查不了」绝不能长得像「没有」——这是本 REQ 的那一条空吞。"""
        self._patch(active_model_state=self._boom)
        r = self.client.get("/api/active")
        self.assertEqual(503, r.status_code)
        self.assertEqual("db_unavailable", r.get_json()["reason"])

    def test_active_ok_exposes_collision_warning(self):
        info = {"id": 6, "version": "v20260905_114026", "model_name": "Transformer",
                "total_rows": 31, "approved": 1, "active_rows": 1, "version_rows": 6}
        self._patch(active_model_state=lambda: ("active", dict(info), object()))
        body = self.client.get("/api/active").get_json()
        self.assertEqual("active", body["state"])
        self.assertEqual("warn", body["level"])
        self.assertIn("6 行", body["warning"])

    def test_models_endpoint_marks_shared_versions(self):
        rows = [{"id": 1, "version": "vA", "model_name": "决策树", "auc": 0.6},
                {"id": 2, "version": "vA", "model_name": "随机森林", "auc": 0.6},
                {"id": 3, "version": "vB", "model_name": "LSTM", "auc": 0.6}]
        self._patch(get_model_history=lambda limit=20: rows,
                    version_row_counts=lambda: {"vA": 2, "vB": 1})
        body = self.client.get("/api/models").get_json()
        self.assertEqual([2, 2, 1], [r["version_rows"] for r in body])

    def test_models_endpoint_db_down_says_cannot_query(self):
        self._patch(get_model_history=self._boom)
        r = self.client.get("/api/models")
        self.assertEqual(503, r.status_code)
        self.assertEqual("db_unavailable", r.get_json()["reason"])

    def test_pending_marks_unapprovable_by_version(self):
        rows = [{"id": 1, "version": "vA", "model_name": "决策树"},
                {"id": 2, "version": "vB", "model_name": "LSTM"}]
        self._patch(get_pending_models=lambda limit=20: rows,
                    version_row_counts=lambda: {"vA": 3, "vB": 1})
        body = self.client.get("/api/pending").get_json()
        self.assertFalse(body[0]["approvable"], "撞号版本还能按号批准")
        self.assertTrue(body[1]["approvable"], "唯一版本被误标成不可批准")

    def test_health_ledger_line_says_rows_not_versions(self):
        """旧写法把 COUNT(*) 行数说成"个版本"，还无条件 status=fresh。"""
        def conn_factory(**kw):
            def answer(sql, params):
                if "COUNT(DISTINCT version)" in sql:
                    return [{"c": 15}]
                if "HAVING COUNT(*) > 1" in sql:
                    return [{"c": 4}]
                if "MAX(finished_at)" in sql:
                    return [{"m": None}]
                if "COUNT(*)" in sql:
                    return [{"c": 31}]
                raise AssertionError(sql)
            return FakeConn(answer)
        orig = pymysql.connect
        pymysql.connect = conn_factory
        try:
            body = self.client.get("/api/health").get_json()
        finally:
            pymysql.connect = orig
        ledger = [s for s in body["sources"] if s["label"] == "模型台账"]
        self.assertEqual(1, len(ledger), f"健康条里没有模型台账那一条：{body['sources']}")
        human = ledger[0]["human"]
        self.assertIn("31 行记录", human)
        self.assertIn("15 个版本号", human)
        self.assertIn("4 个号被多行共用", human)
        self.assertEqual("stale", ledger[0]["status"], "撞号还在说 fresh")

    def test_approve_maps_ambiguity_to_400_with_advice(self):
        def boom(version, operator="local", notes="", row_id=None):
            raise ValueError("版本号 vA 对应 6 行（#1=决策树…），分不清要处理哪一个——请按 id 逐条操作")
        self._patch(approve_model=boom)
        wa.WRITE_API_KEY = "k"
        r = self.client.post("/api/approve", json={"id": 1},
                             headers={"X-API-Key": "k"})
        self.assertEqual(400, r.status_code)
        self.assertEqual("target_not_unique", r.get_json()["reason"])
        self.assertIn("请按 id", r.get_json()["error"])

    def test_approve_rejects_non_numeric_id_without_touching_db(self):
        wa.WRITE_API_KEY = "k"
        self._patch(approve_model=lambda *a, **k: self.fail("坏 id 竟然进到了写路径"))
        r = self.client.post("/api/approve", json={"id": "1; DROP TABLE"},
                             headers={"X-API-Key": "k"})
        self.assertEqual(400, r.status_code)
        self.assertIn("整数", r.get_json()["error"])

    def test_approve_without_target_is_400(self):
        wa.WRITE_API_KEY = "k"
        r = self.client.post("/api/approve", json={}, headers={"X-API-Key": "k"})
        self.assertEqual(400, r.status_code)

    def test_predictions_names_the_identity_risk(self):
        self._patch(version_row_counts=lambda: {"vA": 6})
        orig_log = wa._latest_log
        wa._latest_log = lambda: ({"time": "2026-09-05T11:40:29", "version": "vA",
                                   "best_model": "决策树", "best_auc": 0.6,
                                   "all_results": {"a": 1, "b": 2, "c": 3, "d": 4,
                                                   "e": 5, "f": 6},
                                   "latest_predictions": [{"trade_date": "2026-08-28",
                                                           "probability": 0.6,
                                                           "prediction": 1}]}, None)
        try:
            body = self.client.get("/api/predictions").get_json()
        finally:
            wa._latest_log = orig_log
        self.assertEqual(6, body["version_rows"])
        self.assertEqual(6, body["models_in_run"], "同一次跑训了几个模型没算出来")
        self.assertEqual("warn", body["level"])
        self.assertEqual(["2026-08-28"], body["signal_dates"])
        self.assertIn("对应 6 行", body["identity_warning"])
        self.assertIn("指不到一个确定的权重文件", body["identity_warning"])

    def test_predictions_forwards_ce_and_backtest_verbatim(self):
        """交叉熵"跑了但失败"只有 {"status": 原因} 一种形状，接口必须原样带出去。

        前端那三档（出数 / 跑过但失败 / 这一轮没有）就靠这个键分。这里顺手加一句
        `if ce.get("cross_entropy")` 过滤，那一档在界面上就永远进不去——而 JS 层的
        三态用例照样全绿（它喂的是自己的 payload），所以这条必须钉在 python 侧。
        """
        orig_log = wa._latest_log
        wa._latest_log = lambda: ({"time": "2026-09-26T09:00:00", "version": "vB",
                                   "backtest": {},
                                   "cross_entropy": {"status": "数据不足"}}, None)
        try:
            body = self.client.get("/api/predictions").get_json()
        finally:
            wa._latest_log = orig_log
        self.assertEqual({"status": "数据不足"}, body["cross_entropy"],
                         "失败原因被接口过滤掉了，前端只剩两态可分")
        self.assertEqual({}, body["backtest"])

    def test_four_nothings_on_the_log_surface_are_four_sentences(self):
        """日志文件不在 / 空列表 / JSON 坏了 / 这一轮没回测 —— 四句话必须不一样。

        旧写法这四态在界面上是同一句"暂无数据"，其中"JSON 坏了"那一格还会抛栈变裸 500。
        """
        orig_path = wa.LOG_PATH
        d = tempfile.mkdtemp(prefix="qp_log_states_")
        p = os.path.join(d, "pipeline_log.json")
        try:
            wa.LOG_PATH = p
            reasons = {}
            r = self.client.get("/api/backtest")
            reasons["file_absent"] = (r.status_code, r.get_json()["reason"])

            with open(p, "w", encoding="utf-8") as f:
                json.dump([], f)
            r = self.client.get("/api/backtest")
            reasons["empty_list"] = (r.status_code, r.get_json()["reason"])

            with open(p, "w", encoding="utf-8") as f:
                f.write('{"broken": ')
            r = self.client.get("/api/backtest")
            reasons["broken_json"] = (r.status_code, r.get_json()["reason"])

            with open(p, "w", encoding="utf-8") as f:
                json.dump([{"time": "x", "backtest": {}}], f)
            r = self.client.get("/api/backtest")
            reasons["run_without_backtest"] = (r.status_code, r.get_json()["reason"])
        finally:
            wa.LOG_PATH = orig_path
            shutil.rmtree(d, ignore_errors=True)

        got = {v[1] for v in reasons.values()}
        self.assertEqual({"no_run_yet", "empty_log", "source_unavailable",
                          "no_backtest_in_run"}, got, f"四种\u201c没有\u201d没被分开：{reasons}")
        self.assertEqual(503, reasons["broken_json"][0], "日志坏了应当 503，不是 404")
        self.assertEqual(404, reasons["file_absent"][0])
        self.assertEqual(404, reasons["run_without_backtest"][0])


# ============================ 6. 活体闸：真连一次 MySQL ============================

@needs_import
class TestLiveAgreement(unittest.TestCase):
    """不注入任何替身，真读一次现网库。

    只测桩会验字符串不验现网产物：`version_rows` 这条修法到底对不对，只有拿真库里
    `GROUP BY version HAVING COUNT(*)>1` 自己算一遍才对得上。**全程只读。**
    """

    def setUp(self):
        # 先证明探针工具自己可用：假 pymysql.connect 泄漏过一次，那条"活体闸"
        # 拿到的是 1 列假行、差点被读成通过（AGENTS §7.1 教训 6 的同族）。
        self.assertIs(pymysql.connect, _REAL_CONNECT,
                      "pymysql.connect 已被前面的测试换成替身，这条不是活体闸")
        try:
            self.conn = pymysql.connect(**mm.MYSQL_CONFIG)
        except Exception as e:
            print(f"\n[live] 没测到：数据库连不上（{type(e).__name__}: {e}）——"
                  f"这条 skip 不算通过，现网一致性未经验证")
            self.skipTest("live MySQL 不可用")
        self.assertIsInstance(self.conn, pymysql.connections.Connection,
                              "拿到的不是真连接，后面的比对全部作废")

    def tearDown(self):
        if getattr(self, "conn", None):
            self.conn.close()

    def _live_counts(self):
        cur = self.conn.cursor()
        cur.execute("SELECT version, COUNT(*) n FROM model_versions GROUP BY version")
        out = {v: n for v, n in cur.fetchall()}
        cur.close()
        return out

    def test_api_models_agrees_with_live_group_by(self):
        live = self._live_counts()
        with wa.app.test_client() as c:
            body = c.get("/api/models").get_json()
        self.assertTrue(isinstance(body, list) and body,
                        f"/api/models 没返回列表：{body}")
        for row in body:
            self.assertEqual(live.get(row["version"], 0), row["version_rows"],
                             f"# {row['id']} 版本 {row['version']}：API 说 "
                             f"{row['version_rows']} 行，真库算出 {live.get(row['version'])}")
        n_api = sum(1 for row in body if row["version_rows"] > 1)
        n_live = sum(1 for row in body if live.get(row["version"], 0) > 1)
        self.assertEqual(n_live, n_api)
        print(f"\n[live] /api/models 与真库 GROUP BY 一致：{len(body)} 行里 "
              f"{n_api} 行的版本号被多行共用")

    def test_live_active_state_is_one_of_the_six(self):
        state, info, data = mm.active_model_state()
        known = {"no_rows", "none_approved", "approved_not_active",
                 "active_file_missing", "active_unreadable", "active"}
        self.assertIn(state, known, f"现网取到了文档外的态：{state}")
        print(f"\n[live] active_model_state() = {state}"
              f"｜counts={info if state != 'active' else '（有 active 模型）'}"
              f"｜带模型对象={data is not None}")

    def test_live_legacy_rows_untouched(self):
        """本轮承诺不回填、不改存量行：撞号版本数与工单 §1 的实测同量级（只读复核）。"""
        live = self._live_counts()
        clash = {v: n for v, n in live.items() if n > 1}
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM model_versions")
        total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM model_approvals")
        approvals = cur.fetchone()[0]
        cur.close()
        print(f"\n[live] 台账 {total} 行 / {len(live)} 个版本号 / "
              f"{len(clash)} 个号被多行共用 / 审批日志 {approvals} 条")
        self.assertGreaterEqual(total, 31, "行数比开工时少 = 有人删了历史（本轮只读）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
