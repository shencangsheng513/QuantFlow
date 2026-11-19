"""特征重要性那一格的接口侧守卫（REQ-20260927-084）。

钉住本仓 2026-09-27 之前真实存在的三种塌陷：

1. **硬选模型**：前端 `models['xgboost'] || models['random_forest'] || …` 挑第一个有的，
   于是"画的是 xgboost 的重要性、标题写着本轮胜出的决策树"可以长期成立。
   现网实测：最新一轮（2026-09-05T11:40:27）best_model 是 决策树，而 xgboost 也有数据
   —— 旧代码拿的正是 xgboost 那一张。
2. **四种"没有"塌成一句**：文件不在 / 日志空列表 / JSON 坏了 / 这一轮没落数据，
   接口本来已经分开发言，但 envelope 一旦把它们抹平，界面上就再也分不出。
3. **出处缺件**：图有了，但没人说这是哪个模型、哪一轮、什么时候跑的。

跑法：`python -m unittest tests.test_featimp_api -v`
**全程不写真库、不写现网日志**：LOG_PATH 一律指向 tempfile.mkdtemp()，tearDown 还原。
最后一类（TestRealArtifact）不注入替身、真读一次盘上的 logs/pipeline_log.json。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import src.web_app as wa
    from config import MODELS
except Exception as e:  # 环境不全时报错，不许静默跳过
    wa = None
    MODELS = {}
    IMPORT_ERROR = e
else:
    IMPORT_ERROR = None

needs_import = unittest.skipIf(wa is None, f"导入失败：{IMPORT_ERROR!r}")

# 现网 #2 那条记录的形状照抄（6 个模型都训过、4 个有重要性、胜出的是决策树）
FI = {
    "logistic_regression": [{"feature": "ma5", "importance": 0.4}],
    "decision_tree": [{"feature": "ma5", "importance": 0.31},
                      {"feature": "rsi14", "importance": 0.12}],
    "random_forest": [{"feature": "vol20", "importance": 0.2}],
    "xgboost": [{"feature": "ma5", "importance": 0.9}],
}
ALL6 = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lstm", "transformer"]


def record(best="决策树", fi=None, trained=None, version="v20260905_114026"):
    """一条流水线日志记录。trained = 本轮实际训过的模型键（all_results 的键）。"""
    trained = ALL6 if trained is None else trained
    return {
        "time": "2026-09-05T11:40:27.470440",
        "version": version,
        "best_model": best,
        "best_auc": 0.5088,
        "all_results": {k: {"auc": 0.5} for k in trained},
        "feature_importance": FI if fi is None else fi,
        "latest_predictions": [],
        "backtest": {},
    }


@needs_import
class TestFeatImpEnvelope(unittest.TestCase):
    """模块直调：认模型那一半的判定表。"""

    def test_display_name_matches_its_snake_key(self):
        """日志里 best_model 存的是中文显示名（现网 #2 = 决策树），键是 snake_case。"""
        keys = list(FI.keys())
        got = wa._best_key_of("决策树", keys)
        self.assertIn("decision_tree", keys)
        self.assertEqual("decision_tree", got,
                         f"胜出模型认不出自己的数据 = 退回硬选：{got}")

    def test_english_spelling_in_log_still_resolves(self):
        """现网 #1 存的是 'RandomForest'（没下划线、首字母大写），同一条链要能认。"""
        self.assertEqual("random_forest", wa._best_key_of("RandomForest", list(FI.keys())))
        self.assertEqual("random_forest", wa._best_key_of("random_forest", list(FI.keys())))

    def test_unmatched_best_model_gives_null_not_a_guess(self):
        """认不出就 None。返回"随便第一个"正是本 REQ 要禁掉的那件事。"""
        keys = list(FI.keys())
        self.assertIsNone(wa._best_key_of("KNN", keys))
        self.assertIsNone(wa._best_key_of("", keys))
        self.assertIsNone(wa._best_key_of(None, keys))
        # 空 keys 不许 IndexError
        self.assertIsNone(wa._best_key_of("决策树", []))

    def test_best_model_never_points_outside_the_data(self):
        """best_key 必须是 models 里真实存在的键，否则前端拿到图也不知道是谁的。"""
        env = wa._featimp_envelope(record())
        self.assertIn(env["best_key"], env["models"])
        # 胜出模型压根没落数据（现网 #0 那一轮 fi 是 None / 空 dict）：键必须 None 而不是"挑一个"
        no_data = [record(fi={}), dict(record(fi={}), feature_importance=None),
                   record(fi={"lstm": []})]
        for rec in no_data:
            e = wa._featimp_envelope(rec)
            self.assertIsNone(e["best_key"], f"没有数据还硬指一个键：{e['best_key']}")

    def test_models_trained_without_importance_are_listed(self):
        """本轮训了 6 个、只有 4 个有重要性：剩下 2 个要点名，不许静默消失。"""
        env = wa._featimp_envelope(record())
        self.assertEqual({"lstm", "transformer"}, set(env["models_without_importance"]),
                         env["models_without_importance"])

    def test_envelope_carries_provenance_three_pieces(self):
        env = wa._featimp_envelope(record())
        self.assertEqual("v20260905_114026", env["version"])
        self.assertEqual("2026-09-05T11:40:27.470440", env["run_time"])
        self.assertEqual("决策树", env["best_model"])

    def test_missing_pieces_do_not_get_fabricated(self):
        """老日志没有 best_model / version：宁可给空串，让前端说"缺失"。"""
        env = wa._featimp_envelope({"time": "x", "feature_importance": FI})
        self.assertEqual("", env["best_model"])
        self.assertIsNone(env["best_key"])
        self.assertEqual([], env["models_without_importance"])


@needs_import
class TestFeatImpApi(unittest.TestCase):
    """test_client 进程内打接口：断言的是**给前端的那句话**，不是内部返回值。"""

    def setUp(self):
        self.client = wa.app.test_client()
        self.orig_path = wa.LOG_PATH
        self.dir = tempfile.mkdtemp(prefix="qp_featimp_")
        self.path = os.path.join(self.dir, "pipeline_log.json")
        wa.LOG_PATH = self.path        # 重定向在第一条断言之前做完

    def tearDown(self):
        wa.LOG_PATH = self.orig_path
        shutil.rmtree(self.dir, ignore_errors=True)
        self.assertFalse(os.path.exists(self.dir), "临时目录没删掉（Windows 句柄未释放）")

    def _write(self, payload, raw=False):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(payload if raw else json.dumps(payload))

    def test_four_nothings_are_four_sentences(self):
        states = {}
        r = self.client.get("/api/feature-importance")
        states["file_absent"] = (r.status_code, r.get_json()["reason"])

        self._write([])
        r = self.client.get("/api/feature-importance")
        states["empty_list"] = (r.status_code, r.get_json()["reason"])

        self._write('{"broken": ', raw=True)
        r = self.client.get("/api/feature-importance")
        states["broken_json"] = (r.status_code, r.get_json()["reason"])

        self._write([dict(record(fi={}), feature_importance=None)])
        r = self.client.get("/api/feature-importance")
        states["run_without_fi"] = (r.status_code, r.get_json()["reason"])

        self.assertEqual({"no_run_yet", "empty_log", "source_unavailable",
                          "no_feature_importance_in_run"},
                         {v[1] for v in states.values()}, f"四种\u201c没有\u201d没被分开：{states}")
        want = {"file_absent": (404, "no_run_yet"),
                "empty_list": (404, "empty_log"),
                "broken_json": (503, "source_unavailable"),
                "run_without_fi": (404, "no_feature_importance_in_run")}
        for name, exp in want.items():
            self.assertEqual(exp, states[name], f"{name} 那一格的 (状态码, reason) 变了")

    def test_error_bodies_carry_no_envelope_keys(self):
        """错误那一侧不许混进 models：混了前端就得自己判"是空数组还是出错"。"""
        self._write([])
        body = self.client.get("/api/feature-importance").get_json()
        self.assertEqual({"error", "reason"}, set(body.keys()), body)

    def test_success_body_is_the_envelope_verbatim(self):
        """跨层逐字比：接口吐的 models 就是日志里那一份，没被过滤、没被换键。"""
        rec = record()
        self._write([rec])
        body = self.client.get("/api/feature-importance").get_json()
        self.assertEqual(200, self.client.get("/api/feature-importance").status_code)
        self.assertEqual(json.dumps(rec["feature_importance"], sort_keys=True, ensure_ascii=False),
                         json.dumps(body["models"], sort_keys=True, ensure_ascii=False),
                         "接口改了 models 的形状/内容")
        self.assertEqual("decision_tree", body["best_key"])
        self.assertEqual({"models", "best_model", "best_key", "version", "run_time",
                          "models_without_importance"}, set(body.keys()))
        # 与模块直调结果一致（接口这一层不许再加工）
        self.assertEqual(wa._featimp_envelope(rec), body)

    def test_empty_feature_importance_dict_is_not_reported_as_success(self):
        """`feature_importance: {}` 是"跑完没落数据"，不是"有一个空模型"。"""
        self._write([record(fi={})])
        r = self.client.get("/api/feature-importance")
        self.assertEqual(404, r.status_code)
        self.assertEqual("no_feature_importance_in_run", r.get_json()["reason"])

    def test_broken_log_error_names_the_file(self):
        """503 那句必须带路径：不然排查的人去查数据库（本仓 2026-09-22 的教训）。"""
        self._write('{"broken": ', raw=True)
        body = self.client.get("/api/feature-importance").get_json()
        self.assertIn("pipeline_log.json", body["error"])
        self.assertNotIn("数据库", body["error"])


@needs_import
class TestRealArtifact(unittest.TestCase):
    """活体闸：不注入替身，真读盘上那份 logs/pipeline_log.json。

    只测手打夹具会验字符串不验现网产物：现网 best_model 有两套拼法（'随机森林' 与
    'RandomForest'），夹具里没有这一条就永远测不到归一化那一支。
    """

    def setUp(self):
        self.path = os.path.join(str(ROOT), "logs", "pipeline_log.json")
        if not os.path.exists(self.path):
            print(f"\n[real] 没测到：现网日志不在（{self.path}）——这是未入库的本地产物，"
                  f"这条 skip 不算通过")
            self.skipTest("logs/pipeline_log.json 不存在")
        with open(self.path, "r", encoding="utf-8") as f:
            self.logs = json.load(f)
        self.assertIsInstance(self.logs, list)
        self.assertTrue(self.logs, "现网日志是空列表")

    def test_every_run_best_key_agrees_with_best_model(self):
        """独立口径重算一遍：接口认的键必须就是 MODELS 显示名对上号的那一个。

        现网三条记录里 best_model 有两套拼法（'随机森林' / '决策树' / 'RandomForest'），
        手打夹具造不出这个多样性，所以这条只读盘上的真产物。
        """
        checked = 0
        for i, rec in enumerate(self.logs):
            env = wa._featimp_envelope(rec)
            if not env["models"]:
                continue
            checked += 1
            best = rec.get("best_model") or ""
            want = [k for k, v in MODELS.items() if v.get("name") == best]
            if want:
                self.assertEqual([env["best_key"]], want,
                                 f"第 {i} 条 best_model={best!r}：接口指到 {env['best_key']!r}，"
                                 f"MODELS 表说该指 {want}")
            else:
                norm = lambda s: str(s).replace("_", "").replace(" ", "").lower()
                if env["best_key"] is None:
                    # 认不出的唯一正当理由：没有任何一个键归一化后等于 best_model
                    self.assertNotIn(norm(best), {norm(k) for k in env["models"]},
                                     f"第 {i} 条 best_model={best!r}：明明有键能对上却说认不出，"
                                     f"白丢一张图")
                else:
                    self.assertIn(env["best_key"], env["models"],
                                  f"第 {i} 条 best_model={best!r} 却取了个没数据的键")
                    self.assertEqual(norm(env["best_key"]), norm(best),
                                     f"第 {i} 条指到 {env['best_key']!r}，和 {best!r} 对不上号")
        if checked == 0:
            self.fail("没测到：现网日志里没有任何一轮落了特征重要性数据，这条活体闸空转")
        print(f"\n[real] 真读现网日志 {len(self.logs)} 条，其中 {checked} 条带特征重要性，逐条核对通过")

    def test_no_record_loses_its_models(self):
        """每一条历史记录：all_results 里有、feature_importance 里没有的键都要点名。"""
        for i, rec in enumerate(self.logs):
            env = wa._featimp_envelope(rec)
            expect = {k for k in (rec.get("all_results") or {}) if k not in env["models"]}
            self.assertEqual(expect, set(env["models_without_importance"]),
                             f"第 {i} 条（{rec.get('time')}）漏点名或乱点名")


if __name__ == "__main__":
    unittest.main(verbosity=2)
