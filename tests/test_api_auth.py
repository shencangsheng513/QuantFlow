"""运行时鉴权回归测试 —— 钉住 C1（审批接口曾完全裸奔）。

用 Flask test_client 在进程内打请求，不起端口、不依赖网络。
关键点：require_key 的 wrapper 在**运行时**读取模块级 WRITE_API_KEY，
所以测试里直接改这个变量即可，无需 reload 模块。

运行： python -m unittest tests.test_api_auth -v
"""

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import src.web_app as wa
except Exception as e:  # 环境不全（缺 .env / 依赖）时跳过，不误报失败
    wa = None
    IMPORT_ERROR = e
else:
    IMPORT_ERROR = None


@unittest.skipIf(wa is None, f"无法导入 src.web_app（{IMPORT_ERROR}）—— 环境不全，跳过")
class TestWriteEndpointAuth(unittest.TestCase):
    """C1：POST /api/approve、/api/reject 必须鉴权。"""

    KEY = "test_key_do_not_use_in_prod"

    def setUp(self):
        self._orig_write = wa.WRITE_API_KEY
        self._orig_read = wa.READ_API_KEY
        wa.READ_API_KEY = ""          # 读接口保持公开
        self.client = wa.app.test_client()

    def tearDown(self):
        wa.WRITE_API_KEY = self._orig_write
        wa.READ_API_KEY = self._orig_read

    # ---- fail-closed：这是最重要的一条 ----

    def test_unconfigured_key_rejects_all_writes(self):
        """没配密钥时必须 503 拒绝，绝不能放行。"""
        wa.WRITE_API_KEY = ""
        r = self.client.post("/api/approve", json={"version": "v_dummy"})
        self.assertEqual(503, r.status_code,
                         "未配置 QUANT_WRITE_API_KEY 时应当拒绝写请求（fail-closed），实际放行了。")

    def test_unconfigured_key_rejects_reject_endpoint(self):
        wa.WRITE_API_KEY = ""
        r = self.client.post("/api/reject", json={"version": "v_dummy"})
        self.assertEqual(503, r.status_code)

    # ---- 配了密钥后的行为 ----

    def test_missing_key_header_is_401(self):
        wa.WRITE_API_KEY = self.KEY
        r = self.client.post("/api/approve", json={"version": "v_dummy"})
        self.assertEqual(401, r.status_code, "无 X-API-Key 的请求未被拦截。")

    def test_wrong_key_is_401(self):
        wa.WRITE_API_KEY = self.KEY
        r = self.client.post("/api/approve", json={"version": "v_dummy"},
                             headers={"X-API-Key": "wrong_key"})
        self.assertEqual(401, r.status_code, "错误密钥未被拦截。")

    def test_wrong_bearer_token_is_401(self):
        wa.WRITE_API_KEY = self.KEY
        r = self.client.post("/api/approve", json={"version": "v_dummy"},
                             headers={"Authorization": "Bearer wrong_key"})
        self.assertEqual(401, r.status_code)

    def test_correct_key_passes_auth(self):
        """正确密钥必须**放行**：返回 400（缺 version）而不是 401。
        这条是反向验证 —— 只测拦截不测放行，等于没测。"""
        wa.WRITE_API_KEY = self.KEY
        r = self.client.post("/api/approve", json={},
                             headers={"X-API-Key": self.KEY})
        self.assertNotEqual(401, r.status_code, "正确密钥被错误拦截了。")
        self.assertEqual(400, r.status_code,
                         f"鉴权已放行但业务行为异常（期望 400 缺 version），实际 {r.status_code}")

    def test_correct_bearer_token_passes_auth(self):
        wa.WRITE_API_KEY = self.KEY
        r = self.client.post("/api/approve", json={},
                             headers={"Authorization": f"Bearer {self.KEY}"})
        self.assertEqual(400, r.status_code)

    def test_reject_endpoint_also_guarded(self):
        wa.WRITE_API_KEY = self.KEY
        r = self.client.post("/api/reject", json={"version": "v_dummy"})
        self.assertEqual(401, r.status_code)

    # ---- 读接口不应被写密钥误伤 ----

    def test_read_endpoints_stay_public(self):
        wa.WRITE_API_KEY = self.KEY
        for path in ("/api/health", "/api/models", "/api/pending"):
            with self.subTest(path=path):
                r = self.client.get(path)
                self.assertNotEqual(401, r.status_code,
                                    f"读接口 {path} 被写密钥误伤了。")


if __name__ == "__main__":
    unittest.main(verbosity=2)
