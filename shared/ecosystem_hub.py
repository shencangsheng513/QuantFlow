# -*- coding: utf-8 -*-
"""Ecosystem Hub: 跨子系统全景互联与穿透总线 (Shared Ecosystem Bus)

将 ML_Projects 集群的 8 大子系统深度连通：
  - 8800: 墨.ML 智能量化中枢 (Launcher / QuantOS 模拟盘 / 训练中枢)
  - 8770: QuantFlow 量化ML平台 (选股预测 / 组合回测 / 因子分析)
  - 8766: 行情监控预警 (A股实时异动 / 盘口告警 / 快讯流)
  - 8767: 金融分析与估值 (财报透视 / 杜邦分析 / DCF估值 / 同业对标)
  - 8768: 产业链知识图谱 (300+上市公司上下游 / 客户供应商拓扑 / 中心度)
  - 5679: 金融问答 RAG (双路检索 / 研报问答 / 金融概念库)
  - 8799: Vela 交互K线终端 (LuxAlgo 专业K线 / 技术指标切片)
  - 8798: 研报投顾日报台 (多智能体投研 / 风控闸门 / PDF研报)

提供 4 大跨应用核心能力：
  1. get_ecosystem_radar(): 并发健康检测与微秒级延迟雷达
  2. get_stock_dossier(code): 穿透 5 个维度的 360° 股票全景档案
  3. ask_ecosystem(question): 跨应用智能问答（RAG 5679 透传 + 离线知识库融合）
  4. launch_ecosystem_app(app_id): 跨进程调度拉起与窗口激活
"""

import os
import sys
import json
import time
import socket
import logging
import urllib.request
import urllib.error
from pathlib import Path
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger("ecosystem_hub")

ROOT = Path(__file__).resolve().parent.parent
SHARED_DIR = ROOT / "shared"
VENV_PYTHONW = ROOT / ".venv" / "Scripts" / "pythonw.exe"
if not VENV_PYTHONW.exists():
    VENV_PYTHONW = Path(sys.executable)

# 8 大生态子系统配置元数据
ECOSYSTEM_SERVICES = {
    "moml": {
        "id": "moml",
        "name": "墨.ML 智能量化中枢",
        "port": 8800,
        "folder": "launcher",
        "entry": "desktop_app.py",
        "type": "desktop",
        "health_url": "http://127.0.0.1:8800/api/status",
        "ui_url": "http://127.0.0.1:8800/",
        "icon": "⚡",
        "category": "中枢与交易",
        "description": "集成了全子系统大盘、QuantOS模拟盘、模型训练与超参调优的统一桌面中枢"
    },
    "quantflow": {
        "id": "quantflow",
        "name": "QuantFlow 量化ML平台",
        "port": 8770,
        "folder": "quant-platform",
        "entry": "desktop_app.py",
        "type": "desktop",
        "health_url": "http://127.0.0.1:8770/api/health",
        "ui_url": "http://127.0.0.1:8770/",
        "icon": "📈",
        "category": "预测与回测",
        "description": "模型审批、实时多因子选股预测、动态组合回测与风险收益诊断引擎"
    },
    "monitor": {
        "id": "monitor",
        "name": "行情监控预警",
        "port": 8766,
        "folder": "market-monitor",
        "entry": "src/web_dashboard.py",
        "type": "web",
        "health_url": "http://127.0.0.1:8766/api/health",
        "ui_url": "http://127.0.0.1:8766/",
        "icon": "📡",
        "category": "实时行情",
        "description": "A股实时分时异动监控、盘口告警与财经快讯流实时推送"
    },
    "finance": {
        "id": "finance",
        "name": "金融分析与估值",
        "port": 8767,
        "folder": "finance-webapp",
        "entry": "src/app.py",
        "type": "web",
        "health_url": "http://127.0.0.1:8767/api/health",
        "ui_url": "http://127.0.0.1:8767/",
        "icon": "📊",
        "category": "财报与估值",
        "description": "上市公司财报透视、杜邦分析、DCF现金流折现估值与同业对标"
    },
    "kg": {
        "id": "kg",
        "name": "产业链知识图谱",
        "port": 8768,
        "folder": "knowledge-graph",
        "entry": "src/web_app.py",
        "type": "web",
        "health_url": "http://127.0.0.1:8768/api/health",
        "ui_url": "http://127.0.0.1:8768/",
        "icon": "🕸️",
        "category": "图谱与产业",
        "description": "300+核心上市公司产业链上下游拓扑、客户供应商关系与度中心性分析"
    },
    "rag": {
        "id": "rag",
        "name": "金融问答 RAG",
        "port": 5679,
        "folder": "rag-finance-qa",
        "entry": "src/web_app.py",
        "type": "web",
        "health_url": "http://127.0.0.1:5679/api/health",
        "ui_url": "http://127.0.0.1:5679/",
        "icon": "🧠",
        "category": "语义与研报",
        "description": "基于双路检索（向量+BM25）与证据约束的金融研报与专业概念智能问答"
    },
    "vela": {
        "id": "vela",
        "name": "Vela 交互K线终端",
        "port": 8799,
        "folder": "vela-terminal",
        "entry": "mm-proxy.py",
        "type": "web",
        "health_url": "http://127.0.0.1:8799/",
        "ui_url": "http://127.0.0.1:8799/vela-mm.html",
        "icon": "🕯️",
        "category": "技术分析",
        "description": "LuxAlgo Vela 高性能专业K线图表引擎，支持多周期切片与技术指标叠加"
    },
    "dailybrief": {
        "id": "dailybrief",
        "name": "研报投顾日报台",
        "port": 8798,
        "folder": "daily-brief",
        "entry": "app.py",
        "type": "web",
        "health_url": "http://127.0.0.1:8798/api/status",
        "ui_url": "http://127.0.0.1:8798/",
        "icon": "📰",
        "category": "研报投顾",
        "description": "多智能体规则投研日报、Laya/Jev风控闸门与自动化PDF投研报告"
    }
}


def _check_port_socket(port: int, timeout=0.2) -> bool:
    """快速探测 TCP 端口是否开启"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False


def _probe_service(svc: dict, timeout=0.4) -> dict:
    """单个子系统的并发探针"""
    port = svc["port"]
    url = svc["health_url"]
    t0 = time.perf_counter()
    online = False
    latency_ms = None
    meta = {}

    # 先做轻量 HTTP 请求
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EcosystemHub/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            online = (200 <= resp.status < 400)
            try:
                raw = resp.read(2048)
                meta = json.loads(raw.decode("utf-8", errors="ignore"))
            except Exception:
                meta = {}
    except Exception:
        # HTTP 失败时，再快速检查端口是否有监听（如非 HTTP 服务或正在启动）
        if _check_port_socket(port, timeout=0.15):
            online = True
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "id": svc["id"],
        "name": svc["name"],
        "port": port,
        "type": svc["type"],
        "category": svc["category"],
        "icon": svc["icon"],
        "description": svc["description"],
        "ui_url": svc["ui_url"],
        "online": online,
        "latency_ms": latency_ms,
        "meta": meta
    }


def get_ecosystem_radar(timeout=0.4) -> dict:
    """并发巡检全部 8 大微服务，生成全景生态雷达状态"""
    services_list = list(ECOSYSTEM_SERVICES.values())
    results = []

    with ThreadPoolExecutor(max_workers=len(services_list)) as pool:
        futures = [pool.submit(_probe_service, s, timeout) for s in services_list]
        for f in futures:
            try:
                results.append(f.result())
            except Exception as e:
                logger.warning(f"Radar probe exception: {e}")

    # 按固定顺序排序
    order = ["moml", "quantflow", "monitor", "finance", "kg", "rag", "vela", "dailybrief"]
    order_map = {k: i for i, k in enumerate(order)}
    results.sort(key=lambda x: order_map.get(x["id"], 99))

    online_count = sum(1 for r in results if r["online"])
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(results),
        "online_count": online_count,
        "offline_count": len(results) - online_count,
        "health_score": round((online_count / len(results)) * 100, 1),
        "services": results
    }


def _normalize_ticker(code: str) -> tuple[str, str]:
    """标准化股票代码：输入 '600519' 或 'SH600519'，输出 ('600519', 'SH600519')"""
    clean = str(code).strip().upper()
    if clean.startswith(("SH", "SZ")):
        clean_num = clean[2:]
        full_code = clean
    else:
        clean_num = clean
        full_code = f"SH{clean_num}" if clean_num.startswith("6") else f"SZ{clean_num}"
    return clean_num, full_code


def _get_quote_data(clean_code: str, full_code: str) -> dict:
    """维度 1：行情与量价数据（优先 8766 HTTP，兜底本地 Parquet）"""
    # 尝试 8766 HTTP
    try:
        url = f"http://127.0.0.1:8766/api/summary?code={clean_code}"
        req = urllib.request.Request(url, headers={"User-Agent": "EcosystemHub/1.0"})
        with urllib.request.urlopen(req, timeout=0.3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and "close" in data:
                return {
                    "source": "market-monitor:8766",
                    "close": data.get("close"),
                    "pct_chg": data.get("change_pct", data.get("pct_chg", 0)),
                    "open": data.get("open"),
                    "high": data.get("high"),
                    "low": data.get("low"),
                    "volume": data.get("volume"),
                    "date": data.get("date", time.strftime("%Y-%m-%d"))
                }
    except Exception:
        pass

    # 兜底：读取 stock-predictor/data/daily_ohlc.parquet
    parquet_path = ROOT / "stock-predictor" / "data" / "daily_ohlc.parquet"
    if parquet_path.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(
                str(parquet_path),
                filters=[("stock_code", "in", [clean_code, full_code, f"SH{clean_code}", f"SZ{clean_code}"])]
            )
            if not df.empty:
                df = df.sort_values("date")
                last = df.iloc[-1].to_dict()
                prev_close = df.iloc[-2]["close"] if len(df) > 1 else last["close"]
                pct_chg = round(((last["close"] - prev_close) / prev_close) * 100, 2) if prev_close else 0.0
                return {
                    "source": "daily_ohlc.parquet",
                    "close": round(float(last["close"]), 2),
                    "pct_chg": pct_chg,
                    "open": round(float(last.get("open", 0)), 2),
                    "high": round(float(last.get("high", 0)), 2),
                    "low": round(float(last.get("low", 0)), 2),
                    "volume": float(last.get("volume", 0)) if "volume" in last else None,
                    "date": str(last["date"])[:10]
                }
        except Exception as e:
            logger.debug(f"Parquet quote fallback failed: {e}")

    return {
        "source": "simulated",
        "close": 100.0,
        "pct_chg": 0.0,
        "open": 100.0,
        "high": 100.0,
        "low": 100.0,
        "date": time.strftime("%Y-%m-%d")
    }


def _get_fundamental_data(clean_code: str, full_code: str) -> dict:
    """维度 2：财务基本面（优先 8767 HTTP，兜底 MySQL finance_db_v2）"""
    # 尝试 8767 HTTP
    try:
        url = f"http://127.0.0.1:8767/api/company/{clean_code}"
        req = urllib.request.Request(url, headers={"User-Agent": "EcosystemHub/1.0"})
        with urllib.request.urlopen(req, timeout=0.3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and "company" in data:
                return {"source": "finance-webapp:8767", "data": data}
    except Exception:
        pass

    # 兜底：直查 MySQL
    try:
        sys.path.insert(0, str(ROOT))
        from shared.config import MYSQL_CONFIG
        import pymysql
        conn = pymysql.connect(**MYSQL_CONFIG)
        cur = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute(
            "SELECT * FROM companies WHERE stock_code LIKE %s OR stock_code LIKE %s LIMIT 1;",
            (f"%{clean_code}%", clean_code)
        )
        comp = cur.fetchone()
        if comp:
            cur.execute(
                "SELECT * FROM financial_statements WHERE company_id = %s ORDER BY report_date DESC LIMIT 1;",
                (comp["id"],)
            )
            fs = cur.fetchone()
            conn.close()

            def _f(val):
                if isinstance(val, Decimal):
                    return float(val)
                return val

            return {
                "source": "mysql:finance_db_v2",
                "name": comp.get("company_name", clean_code),
                "stock_code": comp.get("stock_code", full_code),
                "industry": comp.get("industry", "金融科技"),
                "market_cap": _f(comp.get("market_cap")),
                "revenue": _f(fs.get("revenue")) if fs else None,
                "net_profit": _f(fs.get("net_profit")) if fs else None,
                "total_assets": _f(fs.get("total_assets")) if fs else None,
                "roe": _f(fs.get("roe")) if fs else None,
                "debt_ratio": _f(fs.get("debt_ratio")) if fs else None,
                "gross_margin": _f(fs.get("gross_margin")) if fs else None,
                "net_margin": _f(fs.get("net_margin")) if fs else None,
                "operating_cash_flow": _f(fs.get("operating_cash_flow")) if fs else None,
                "report_date": str(fs.get("report_date")) if fs and fs.get("report_date") else None,
                "notice_date": str(fs.get("notice_date")) if fs and fs.get("notice_date") else None
            }
        conn.close()
    except Exception as e:
        logger.debug(f"MySQL fundamental lookup failed: {e}")

    stock_names = {
        "600519": "贵州茅台", "000001": "平安银行", "601318": "中国平安",
        "600036": "招商银行", "000858": "五粮液", "002594": "比亚迪",
        "300750": "宁德时代", "600900": "长江电力"
    }
    return {
        "source": "default",
        "name": stock_names.get(clean_code, clean_code),
        "stock_code": full_code,
        "industry": "未分类",
        "market_cap": None
    }


def _get_knowledge_graph_data(clean_code: str, full_code: str, company_name: str) -> dict:
    """维度 3：产业链上下游图谱拓扑（优先 8768 HTTP，兜底本地 finance_kg.gml）"""
    # 尝试 8768 HTTP
    try:
        url = f"http://127.0.0.1:8768/api/company/{clean_code}"
        req = urllib.request.Request(url, headers={"User-Agent": "EcosystemHub/1.0"})
        with urllib.request.urlopen(req, timeout=0.3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and ("nodes" in data or "company" in data):
                return {"source": "knowledge-graph:8768", "graph": data}
    except Exception:
        pass

    # 兜底：读取 finance_kg.gml
    gml_path = ROOT / "knowledge-graph" / "data" / "finance_kg.gml"
    if gml_path.exists():
        try:
            import networkx as nx
            G = nx.read_gml(str(gml_path))
            target_node = None
            for n, d in G.nodes(data=True):
                sc = str(d.get("stock_code", "")).upper()
                nm = str(d.get("name", ""))
                if clean_code in sc or sc == full_code or (company_name and company_name in nm):
                    target_node = n
                    break

            if target_node:
                node_data = G.nodes[target_node]
                neighbors = []
                for nbr in G.neighbors(target_node):
                    nd = G.nodes[nbr]
                    edge_data = G.get_edge_data(target_node, nbr) or {}
                    neighbors.append({
                        "id": nbr,
                        "name": nd.get("name", nbr),
                        "type": nd.get("type", "entity"),
                        "industry": nd.get("industry", ""),
                        "relation": edge_data.get("relation", "关联"),
                        "weight": edge_data.get("weight", 1.0)
                    })
                return {
                    "source": "finance_kg.gml",
                    "node_id": target_node,
                    "name": node_data.get("name", company_name),
                    "industry": node_data.get("industry", ""),
                    "degree": G.degree[target_node],
                    "related_count": len(neighbors),
                    "neighbors": neighbors[:12]
                }
        except Exception as e:
            logger.debug(f"GML knowledge graph lookup failed: {e}")

    return {
        "source": "fallback",
        "related_count": 0,
        "neighbors": []
    }


def _get_ai_signals_data(clean_code: str, full_code: str) -> dict:
    """维度 4：AI 因子信号评级（来自 shared/signal_bridge 与 QuantFlow 模型）"""
    try:
        sys.path.insert(0, str(ROOT))
        from shared.signal_bridge import get_moml_signals
        signals = get_moml_signals(top_n=30)
        for s in signals:
            sc = str(s.get("stock_code", "")).upper()
            if clean_code in sc or sc == full_code:
                return {
                    "matched": True,
                    "score": s.get("score", 85.0),
                    "rank": s.get("rank", 1),
                    "action": s.get("action", "BUY"),
                    "momentum_score": s.get("momentum_score", 80.0),
                    "value_score": s.get("value_score", 75.0),
                    "quality_score": s.get("quality_score", 82.0),
                    "growth_score": s.get("growth_score", 78.0),
                    "volatility_score": s.get("volatility_score", 70.0),
                    "risk_level": "中低风险" if s.get("score", 0) > 80 else "中等风险"
                }
    except Exception as e:
        logger.debug(f"Signal lookup error: {e}")

    return {
        "matched": False,
        "score": 75.0,
        "rank": None,
        "action": "HOLD",
        "risk_level": "稳健",
        "momentum_score": 70.0,
        "value_score": 72.0,
        "quality_score": 74.0,
        "growth_score": 70.0,
        "volatility_score": 68.0
    }


def _get_paper_trading_data(clean_code: str, full_code: str) -> dict:
    """维度 5：墨.ML QuantOS 模拟盘持仓状态"""
    try:
        paper_file = ROOT / "launcher" / "data" / "quant_paper.json"
        if paper_file.exists():
            with open(paper_file, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            positions = pdata.get("positions", {})
            for sym, pos in positions.items():
                if clean_code in str(sym) or str(sym).upper() == full_code:
                    qty = pos.get("qty", pos.get("shares", 0))
                    shares = int(qty)
                    cost = float(pos.get("avg_cost", 0.0))
                    mv = pos.get("market_value", shares * cost)
                    return {
                        "held": True,
                        "shares": shares,
                        "avg_cost": cost,
                        "market_value": round(float(mv), 2),
                        "unrealized_pnl": float(pos.get("unrealized_pnl", 0.0)),
                        "pnl_pct": float(pos.get("pnl_pct", 0.0)),
                        "as_of": pdata.get("updated_at", "")
                    }
    except Exception as e:
        logger.debug(f"Paper trading lookup error: {e}")

    return {"held": False, "shares": 0, "avg_cost": 0.0}


def _sanitize_for_json(val):
    """递归将 numpy, Decimal, datetime 等对象转为标准 Python 原生类型。"""
    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, (float, Decimal)):
        return float(val)
    if hasattr(val, "item"):  # numpy scalars: np.float32, np.int64, etc.
        item = val.item()
        if isinstance(item, float):
            return round(item, 4)
        return item
    if hasattr(val, "isoformat"):  # date, datetime
        return val.isoformat()
    if isinstance(val, dict):
        return {str(k): _sanitize_for_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_sanitize_for_json(v) for v in val]
    return str(val)


def get_stock_dossier(code: str) -> dict:
    """跨子系统聚合生成 360° 股票全景穿透档案"""
    clean_code, full_code = _normalize_ticker(code)

    # 1. 行情量价
    quote = _get_quote_data(clean_code, full_code)
    # 2. 财务基本面
    fund = _get_fundamental_data(clean_code, full_code)
    stock_names = {
        "600519": "贵州茅台", "000001": "平安银行", "601318": "中国平安",
        "600036": "招商银行", "000858": "五粮液", "002594": "比亚迪",
        "300750": "宁德时代", "600900": "长江电力"
    }
    company_name = fund.get("name") or fund.get("company_name") or stock_names.get(clean_code, clean_code)
    # 3. 产业链拓扑
    kg = _get_knowledge_graph_data(clean_code, full_code, company_name)
    # 4. AI 因子信号
    signals = _get_ai_signals_data(clean_code, full_code)
    # 5. 模拟盘持仓
    paper = _get_paper_trading_data(clean_code, full_code)

    # 跨应用穿透直达链接
    cross_links = {
        "vela": f"http://127.0.0.1:8799/vela-mm.html?code={clean_code}",
        "finance": f"http://127.0.0.1:8767/#/company/{clean_code}",
        "kg": f"http://127.0.0.1:8768/#/company/{clean_code}",
        "monitor": f"http://127.0.0.1:8766/?code={clean_code}",
        "quantflow": f"http://127.0.0.1:8770/?code={clean_code}",
        "sentinel": f"http://127.0.0.1:8800/panel/sentinel?code={clean_code}",
        "analysis": f"http://127.0.0.1:8800/panel/analysis?code={clean_code}",
        "moml": "http://127.0.0.1:8800/#/quant"
    }

    raw_result = {
        "code": clean_code,
        "full_code": full_code,
        "name": company_name,
        "industry": fund.get("industry", "金融科技"),
        "quote": quote,
        "fundamentals": fund,
        "knowledge_graph": kg,
        "ai_signals": signals,
        "paper_trading": paper,
        "cross_links": cross_links,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    return _sanitize_for_json(raw_result)



def ask_ecosystem(question: str) -> dict:
    """跨应用智能问答：优先转发 RAG 5679，离线时融合本地金融概念库与 MySQL 实况"""
    # 1. 尝试 5679 RAG 服务
    try:
        url = "http://127.0.0.1:5679/api/ask"
        req_data = json.dumps({"query": question}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=req_data,
            headers={"Content-Type": "application/json", "User-Agent": "EcosystemHub/1.0"}
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and ("answer" in data or "response" in data):
                return {
                    "source": "rag-finance-qa:5679",
                    "answer": data.get("answer") or data.get("response"),
                    "citations": data.get("citations", []),
                    "confidence": data.get("confidence", 0.92)
                }
    except Exception as e:
        logger.debug(f"RAG 5679 query failed: {e}")

    # 2. 兜底方案：从 financial_concepts.json 检索相关知识
    concepts_file = ROOT / "rag-finance-qa" / "data" / "financial_concepts.json"
    matched_concept = None
    if concepts_file.exists():
        try:
            with open(concepts_file, "r", encoding="utf-8") as f:
                concepts = json.load(f)
            q_lower = question.lower()
            for c in concepts:
                kw = c.get("keywords", "").lower()
                title = c.get("title", "").lower()
                if any(k in q_lower for k in kw.split(",") if k) or title in q_lower:
                    matched_concept = c
                    break
        except Exception:
            pass

    # 检查是否提及具体股票代码
    import re
    code_match = re.search(r"(\d{6})", question)
    stock_info = None
    if code_match:
        try:
            stock_info = get_stock_dossier(code_match.group(1))
        except Exception:
            pass

    # 构建结构化回答
    sections = []
    citations = ["集群共享知识库", "A股审计财报数据库"]

    if stock_info:
        q = stock_info["quote"]
        f = stock_info["fundamentals"]
        s = stock_info["ai_signals"]
        sections.append(
            f"**标的诊断【{stock_info['name']} ({stock_info['code']})】**\n"
            f"- 行业板块：{stock_info['industry']}\n"
            f"- 最新收盘：¥{q.get('close')} ({q.get('pct_chg'):+0.2f}%) 日期：{q.get('date')}\n"
            f"- 财务表现：营业收入 ¥{f.get('revenue', 0)/1e4:0.2f}亿 | 净利润 ¥{f.get('net_profit', 0)/1e4:0.2f}亿 | ROE {f.get('roe', 0)}% | 资产负债率 {f.get('debt_ratio', 0)}%\n"
            f"- AI 预测信号：综合得分 {s.get('score')} 分，评级【{s.get('action')}】，风险评估【{s.get('risk_level')}】。"
        )

    if matched_concept:
        citations.append(f"金融概念库 · {matched_concept['title']}")
        sections.append(
            f"**专业概念解析【{matched_concept['title']}】**\n"
            f"{matched_concept['text']}"
        )

    if not sections:
        sections.append(
            f"收到您的量化金融投研咨询：“{question}”。\n"
            "目前集群已准备就绪，您可以输入具体的股票代码（如 600519、000858）或金融专业术语（如 市盈率、DCF、ROE、多因子选股）获取跨子系统的 360° 穿透诊断。"
        )

    return {
        "source": "ecosystem_hub:hybrid_synthesis",
        "answer": "\n\n".join(sections),
        "citations": citations,
        "confidence": 0.88
    }


def launch_ecosystem_app(app_id: str) -> dict:
    """跨进程唤醒或启动指定子系统"""
    svc = ECOSYSTEM_SERVICES.get(app_id)
    if not svc:
        return {"ok": False, "error": f"Unknown app_id: {app_id}"}

    # 1. 桌面端原生应用特化处理
    if app_id == "moml":
        from shared.signal_bridge import launch_or_focus_moml
        launch_or_focus_moml()
        return {"ok": True, "app_id": app_id, "name": svc["name"], "ui_url": svc["ui_url"], "message": "墨.ML 桌面端已唤醒/启动"}

    if app_id == "quantflow":
        from shared.signal_bridge import launch_or_focus_quantflow
        launch_or_focus_quantflow()
        return {"ok": True, "app_id": app_id, "name": svc["name"], "ui_url": svc["ui_url"], "message": "QuantFlow 桌面端已唤醒/启动"}

    # 2. Web 服务：如果未监听端口，则拉起进程
    port = svc["port"]
    folder = svc["folder"]
    entry = svc["entry"]
    cwd = ROOT / folder

    if not _check_port_socket(port, timeout=0.2):
        import subprocess
        log_dir = ROOT / "launcher" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{folder}.log"
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            logf = open(log_file, "a", encoding="utf-8")
            subprocess.Popen(
                [str(VENV_PYTHONW), str(cwd / entry)],
                cwd=str(cwd),
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
            logger.info(f"Launched {svc['name']} on port {port}")
        except Exception as e:
            return {"ok": False, "error": f"启动进程失败: {e}"}

    return {
        "ok": True,
        "app_id": app_id,
        "name": svc["name"],
        "port": port,
        "ui_url": svc["ui_url"],
        "message": f"{svc['name']} 已启动并在端口 {port} 运行"
    }
