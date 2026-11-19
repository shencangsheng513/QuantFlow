# -*- coding: utf-8 -*-
"""Integration tests for Ecosystem Hub endpoints in QuantFlow (web_app.py)."""

import os
import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))

from src.web_app import app


class TestEcosystemInterconnect(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_ecosystem_radar_endpoint(self):
        """测试 /api/ecosystem/radar 返回 8 个子系统探针结果"""
        res = self.client.get("/api/ecosystem/radar?timeout=0.25")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["total"], 8)
        self.assertIn("online_count", data)
        self.assertIn("services", data)
        service_ids = [s["id"] for s in data["services"]]
        for expected in ["moml", "quantflow", "monitor", "finance", "kg", "rag", "vela", "dailybrief"]:
            self.assertIn(expected, service_ids)

    def test_ecosystem_dossier_endpoint(self):
        """测试 /api/ecosystem/dossier/600519 跨子系统全景穿透档案"""
        res = self.client.get("/api/ecosystem/dossier/600519")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["code"], "600519")
        self.assertEqual(data["full_code"], "SH600519")
        self.assertIn("贵州茅台", data["name"])
        self.assertIn("quote", data)
        self.assertIn("fundamentals", data)
        self.assertIn("knowledge_graph", data)
        self.assertIn("ai_signals", data)
        self.assertIn("paper_trading", data)
        self.assertIn("cross_links", data)

        # 检查直达链接
        links = data["cross_links"]
        self.assertIn("vela", links)
        self.assertIn("finance", links)
        self.assertIn("kg", links)
        self.assertIn("sentinel", links)
        self.assertIn("analysis", links)
        self.assertIn("600519", links["vela"])
        self.assertIn("600519", links["sentinel"])

    def test_ecosystem_ask_endpoint(self):
        """测试 /api/ecosystem/ask 智能问答"""
        res = self.client.post(
            "/api/ecosystem/ask",
            data=json.dumps({"question": "贵州茅台 600519 财务与估值状况"}),
            content_type="application/json"
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("answer", data)
        self.assertIn("citations", data)
        self.assertIn("confidence", data)

    def test_ecosystem_ask_empty_question(self):
        """测试空问题返回 400"""
        res = self.client.post(
            "/api/ecosystem/ask",
            data=json.dumps({"question": ""}),
            content_type="application/json"
        )
        self.assertEqual(res.status_code, 400)

    def test_ecosystem_launch_invalid_app(self):
        """测试拉起无效 app_id 返回优雅错误"""
        res = self.client.post("/api/ecosystem/launch/invalid_service")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertFalse(data["ok"])

    def test_dashboard_html_contains_ecosystem_components(self):
        """验证 dashboard/index.html 包含雷达与 360° 穿透弹窗"""
        html_path = ROOT / "dashboard" / "index.html"
        self.assertTrue(html_path.exists())
        content = html_path.read_text(encoding="utf-8")
        self.assertIn("集群全子系统生态互动雷达", content)
        self.assertIn("dossierModal", content)
        self.assertIn("openStockDossier", content)
        self.assertIn("loadEcosystemRadar", content)
        self.assertIn("askCopilot", content)


if __name__ == "__main__":
    unittest.main()
