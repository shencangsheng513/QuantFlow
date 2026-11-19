# -*- coding: utf-8 -*-
"""
tests/test_moml_cross_bridge.py - 墨.ML 与 QuantFlow 跨系统连桥与跨应用接口测试
"""

import os
import sys
import json
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.web_app import app
from shared.signal_bridge import (
    get_moml_signals,
    run_portfolio_backtest,
    get_moml_hub_status,
    get_moml_paper_portfolio,
    push_signals_to_moml_paper
)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_api_active_clean_response(client):
    """验证 /api/active 返回结构化状态（当无模型时按模型身份规范返回 404）。"""
    res = client.get("/api/active")
    assert res.status_code in (200, 404)
    data = res.get_json()
    assert "state" in data
    assert "level" in data


def test_api_bridge_moml_status(client):
    """验证 /api/bridge/moml/status 正常返回中枢在线状态。"""
    res = client.get("/api/bridge/moml/status")
    assert res.status_code == 200
    data = res.get_json()
    assert "online" in data
    assert "services" in data


def test_api_bridge_moml_paper(client):
    """验证 /api/bridge/moml/paper 读取 QuantOS 模拟盘资产。"""
    res = client.get("/api/bridge/moml/paper")
    assert res.status_code == 200
    data = res.get_json()
    assert "cash" in data
    assert "positions" in data


def test_api_bridge_push_paper(client):
    """验证从 QuantFlow 向 墨.ML 模拟盘一键推单建仓与重置闭环。"""
    # 模拟分配 100,000 元
    payload = {"amount": 100000}
    res = client.post("/api/bridge/moml/push-paper",
                      data=json.dumps(payload),
                      content_type="application/json")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] in ("success", "failed")
    assert "cash_remaining" in data
    assert "positions" in data

    # 测试完后平仓重置模拟盘保持环境整洁
    from launcher import quant_os
    quant_os.paper_reset(PROJECT_ROOT / "launcher")
    paper_clean = quant_os.paper_get(PROJECT_ROOT / "launcher")["paper"]
    assert len(paper_clean["positions"]) == 0


def test_api_bridge_moml_paper_cycle(client):
    """验证从 QuantFlow 触发 墨.ML QuantOS 模拟盘盯市结算。"""
    res = client.post("/api/bridge/moml/paper-cycle")
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert "equity" in data
    assert "as_of" in data


def test_api_bridge_moml_paper_sell_and_reset(client):
    """验证从 QuantFlow 端下达单笔平仓与一键重置账户。"""
    # 先下一笔测试买入
    from shared.signal_bridge import paper_order_moml
    paper_order_moml("SH600519", "buy", 100)

    # 验证平仓
    res = client.post("/api/bridge/moml/paper-sell",
                      json={"code": "SH600519", "qty": 100})
    assert res.status_code == 200
    assert res.get_json()["ok"] is True

    # 验证重置
    res_rst = client.post("/api/bridge/moml/paper-reset")
    assert res_rst.status_code == 200
    assert res_rst.get_json()["ok"] is True


def test_api_bridge_moml_agent_research(client):
    """验证调度 墨.ML 多Agent投研议会评估标的。"""
    res = client.post("/api/bridge/moml/agent-research",
                      json={"code": "SH600519", "note": "茅台基本面测试"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert "report" in data
    assert "consensus" in data["report"]
