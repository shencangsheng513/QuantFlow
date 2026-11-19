# -*- coding: utf-8 -*-
"""端到端实测运行器 (End-to-End Live Verification Harness)

真实调起并联动 QuantFlow (8770) 与 墨.ML (8800) 两套系统：
  1. 真实网络通信探测（HTTP GET / POST）
  2. 全景生态雷达巡检（8 大服务毫秒级状态）
  3. 360° 股票档案穿透（行情+财报+知识图谱+AI信号+模拟盘+跨端跳转）
  4. 跨应用闭环建仓（QuantFlow 一键推单 -> QuantOS 写入 -> 档案即时体现持仓）
  5. 跨端研报与晚报联动（Sentinel 晚报 + Analysis 对标）
  6. 跨系统 AI Copilot 事实研报语义问答
"""

import os
import sys
import json
import time
import socket
import logging
import subprocess
import urllib.request
import urllib.error
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e_verifier")

ROOT = Path(r"D:\ML_Projects")
QUANT_ROOT = ROOT / "quant-platform"
LAUNCHER_ROOT = ROOT / "launcher"
SHARED_ROOT = ROOT / "shared"
PYTHON_EXE = ROOT / ".venv" / "Scripts" / "python.exe"

sys.path.insert(0, str(QUANT_ROOT))
sys.path.insert(0, str(QUANT_ROOT / "src"))
sys.path.insert(0, str(LAUNCHER_ROOT))
sys.path.insert(0, str(ROOT))


def check_port(port: int, timeout=0.2) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False


def http_get(url: str, timeout=5.0) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, headers={"User-Agent": "E2EVerifier/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            content = resp.read().decode("utf-8", errors="ignore")
            try:
                return status, json.loads(content)
            except Exception:
                return status, content
    except urllib.error.HTTPError as e:
        content = e.read().decode("utf-8", errors="ignore")
        try:
            return e.code, json.loads(content)
        except Exception:
            return e.code, content
    except Exception as e:
        return 0, str(e)


def http_post(url: str, body: dict, timeout=5.0) -> tuple[int, dict | str]:
    raw_data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw_data,
        headers={"Content-Type": "application/json", "User-Agent": "E2EVerifier/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            content = resp.read().decode("utf-8", errors="ignore")
            try:
                return status, json.loads(content)
            except Exception:
                return status, content
    except urllib.error.HTTPError as e:
        content = e.read().decode("utf-8", errors="ignore")
        try:
            return e.code, json.loads(content)
        except Exception:
            return e.code, content
    except Exception as e:
        return 0, str(e)


def run_e2e_live_test():
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "steps": [],
        "passed": 0,
        "failed": 0,
        "total": 0
    }

    procs_to_clean = []

    def record_step(name: str, passed: bool, details: dict):
        report["total"] += 1
        if passed:
            report["passed"] += 1
            logger.info(f"✔ [PASSED] {name}")
        else:
            report["failed"] += 1
            logger.error(f"✘ [FAILED] {name} detail={details}")
        report["steps"].append({"name": name, "passed": passed, "details": details})

    try:
        logger.info("=== 启动端到端全链路实测 (E2E Live Verification) ===")

        # 1. 确保 8770 (QuantFlow) 后台运行
        if not check_port(8770):
            logger.info("8770 尚未启动，启动 QuantFlow 后台进程...")
            qf_proc = subprocess.Popen(
                [str(PYTHON_EXE), str(QUANT_ROOT / "src" / "web_app.py")],
                cwd=str(QUANT_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
            procs_to_clean.append(qf_proc)
            for _ in range(30):
                if check_port(8770):
                    break
                time.sleep(0.3)

        record_step("QuantFlow (8770) 服务连通就绪", check_port(8770), {"port": 8770})

        # 2. 确保 8800 (墨.ML Hub) 后台运行
        if not check_port(8800):
            logger.info("8800 尚未启动，启动 墨.ML 后台进程...")
            moml_script = "import sys, time; sys.path.insert(0, r'D:\\ML_Projects\\launcher'); sys.path.insert(0, r'D:\\ML_Projects'); from desktop_app import start_hub; start_hub(); time.sleep(180)"
            moml_proc = subprocess.Popen(
                [str(PYTHON_EXE), "-c", moml_script],
                cwd=str(LAUNCHER_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
            procs_to_clean.append(moml_proc)
            for _ in range(30):
                if check_port(8800):
                    break
                time.sleep(0.3)

        record_step("墨.ML (8800) 服务连通就绪", check_port(8800), {"port": 8800})

        # 3. 实测 QuantFlow 前端 HTML 交付件结构
        code, html = http_get("http://127.0.0.1:8770/")
        has_title = "QuantFlow · 量化 ML 平台" in html if isinstance(html, str) else False
        has_radar = "集群全子系统生态互动雷达" in html if isinstance(html, str) else False
        has_modal = "dossierModal" in html if isinstance(html, str) else False
        record_step(
            "QuantFlow 前端页面结构完整性 (包含生态雷达与360°穿透弹窗)",
            code == 200 and has_title and has_radar and has_modal,
            {"status": code, "has_title": has_title, "has_radar": has_radar, "has_modal": has_modal}
        )

        # 4. 实测 QuantFlow 核心 API
        code, health_data = http_get("http://127.0.0.1:8770/api/health")
        record_step("QuantFlow 基础健康接口 /api/health", code == 200 and health_data.get("db_ok") is True, health_data)

        code, act_data = http_get("http://127.0.0.1:8770/api/active")
        act_ok = (code in (200, 404)) and isinstance(act_data, dict) and "state" in act_data
        record_step("QuantFlow 线上模型状态接口 /api/active (防伪四态)", act_ok, {"code": code, "state": act_data.get("state")})

        # 5. 实测 集群全景生态雷达 (/api/ecosystem/radar)
        t0 = time.perf_counter()
        code, radar_data = http_get("http://127.0.0.1:8770/api/ecosystem/radar?timeout=0.4")
        radar_elapsed = round((time.perf_counter() - t0) * 1000, 1)
        services = radar_data.get("services", []) if isinstance(radar_data, dict) else []
        online_svcs = [s["name"] for s in services if s.get("online")]
        record_step(
            "全景生态雷达并发巡检 /api/ecosystem/radar",
            code == 200 and len(services) == 8 and len(online_svcs) >= 2,
            {"elapsed_ms": radar_elapsed, "total": len(services), "online": len(online_svcs), "online_names": online_svcs}
        )

        # 6. 实测 360° 股票全景档案穿透 (/api/ecosystem/dossier/600519)
        t0 = time.perf_counter()
        code, dossier = http_get("http://127.0.0.1:8770/api/ecosystem/dossier/600519")
        dossier_elapsed = round((time.perf_counter() - t0) * 1000, 1)
        dossier_ok = False
        if code == 200 and isinstance(dossier, dict):
            has_q = "quote" in dossier and dossier["quote"].get("close") is not None
            has_f = "fundamentals" in dossier and dossier["fundamentals"].get("revenue") is not None
            has_kg = "knowledge_graph" in dossier and len(dossier["knowledge_graph"].get("neighbors", [])) > 0
            has_ai = "ai_signals" in dossier and dossier["ai_signals"].get("score") is not None
            has_links = "cross_links" in dossier and "vela" in dossier["cross_links"] and "sentinel" in dossier["cross_links"]
            dossier_ok = has_q and has_f and has_kg and has_ai and has_links

        record_step(
            "360° 股票全景档案穿透 /api/ecosystem/dossier/600519",
            dossier_ok,
            {
                "elapsed_ms": dossier_elapsed,
                "stock": f"{dossier.get('name')} ({dossier.get('code')})",
                "close": dossier.get("quote", {}).get("close"),
                "revenue": dossier.get("fundamentals", {}).get("revenue"),
                "roe": dossier.get("fundamentals", {}).get("roe"),
                "kg_neighbors_count": len(dossier.get("knowledge_graph", {}).get("neighbors", [])),
                "cross_links_count": len(dossier.get("cross_links", {}))
            }
        )

        # 7. 实测 墨.ML 连桥状态探针 (/api/bridge/moml/status)
        code, moml_status = http_get("http://127.0.0.1:8770/api/bridge/moml/status")
        record_step(
            "墨.ML (8800) 跨系统双向连桥状态 /api/bridge/moml/status",
            code == 200 and moml_status.get("online") is True,
            moml_status
        )

        # 8. 实测 跨系统实盘下单建仓联动 (/api/bridge/moml/push-paper)
        test_order_payload = {
            "amount": 100000,
            "signals": [{"ticker": "600519", "name": "贵州茅台", "score": 92.5, "weight": 1.0}]
        }
        code, push_res = http_post("http://127.0.0.1:8770/api/bridge/moml/push-paper", test_order_payload)
        push_ok = code == 200 and push_res.get("status") == "success" and push_res.get("orders_count", 0) >= 1
        record_step(
            "跨系统推单到 墨.ML QuantOS 模拟盘 /api/bridge/moml/push-paper",
            push_ok,
            push_res
        )

        # 9. 验证推单后 360° 档案中即时更新持仓状态 (paper_trading.held == True)
        code, updated_dossier = http_get("http://127.0.0.1:8770/api/ecosystem/dossier/600519")
        paper_held = updated_dossier.get("paper_trading", {}).get("held") is True
        held_shares = updated_dossier.get("paper_trading", {}).get("shares", 0)
        record_step(
            "360° 档案即时体现 QuantOS 最新持仓数据",
            paper_held and held_shares > 0,
            {"held": paper_held, "shares": held_shares, "avg_cost": updated_dossier.get("paper_trading", {}).get("avg_cost")}
        )

        # 10. 实测 跨应用投研智能语义问答 (/api/ecosystem/ask)
        qa_payload = {"question": "贵州茅台 600519 盈利水平与市盈率分析"}
        code, qa_res = http_post("http://127.0.0.1:8770/api/ecosystem/ask", qa_payload)
        qa_ok = code == 200 and "answer" in qa_res and len(qa_res.get("citations", [])) > 0
        record_step(
            "跨应用投研智能语义问答 /api/ecosystem/ask",
            qa_ok,
            {"source": qa_res.get("source"), "confidence": qa_res.get("confidence"), "citations": qa_res.get("citations")}
        )

        # 11. 实测 墨.ML 端 Sentinel 晚报报表与数据接口
        code, sent_page = http_get("http://127.0.0.1:8800/panel/sentinel?code=600519")
        has_sent_layout = "企业与行情报表" in sent_page if isinstance(sent_page, str) else False

        code_data, sent_data = http_get("http://127.0.0.1:8800/api/sentinel/data?code=600519")
        sent_data_ok = code_data == 200 and sent_data.get("ok") is True and "watch" in sent_data.get("data", {})

        record_step(
            "墨.ML 端 Sentinel 瑞士晚报报表与数据接口 /panel/sentinel & /api/sentinel/data",
            code == 200 and has_sent_layout and sent_data_ok,
            {"html_code": code, "data_code": code_data, "code_requested": "600519"}
        )

        # 12. 实测 墨.ML 端 Analysis 同业对标报表面板
        code, anl_page = http_get("http://127.0.0.1:8800/panel/analysis?code=600519")
        has_anl_layout = "可比公司分析" in anl_page if isinstance(anl_page, str) else False
        record_step(
            "墨.ML 端 Analysis 同业对标报表面板 /panel/analysis",
            code == 200 and has_anl_layout,
            {"status": code, "has_anl_layout": has_anl_layout}
        )

        # 13. 实测 墨.ML 端 QuantOS 策略面板
        code, qos_page = http_get("http://127.0.0.1:8800/panel/quantos")
        has_qos_layout = "QuantOS 策略" in qos_page if isinstance(qos_page, str) else False
        record_step(
            "墨.ML 端 QuantOS 策略与模拟盘面板 /panel/quantos",
            code == 200 and has_qos_layout,
            {"status": code, "has_qos_layout": has_qos_layout}
        )

    finally:
        # 清理本测试拉起的临时子进程
        for p in procs_to_clean:
            try:
                p.terminate()
            except Exception:
                pass

    # 生成落盘实测报告
    report_file = QUANT_ROOT / "tests" / "E2E_VERIFICATION_REPORT.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(f"\n=======================================================")
    logger.info(f"端到端实测汇总: 共 {report['total']} 项, 通过 {report['passed']} 项, 失败 {report['failed']} 项")
    logger.info(f"完整实测日志与明细落盘: {report_file}")
    logger.info(f"=======================================================\n")

    return report


if __name__ == "__main__":
    rep = run_e2e_live_test()
    if rep["failed"] > 0:
        sys.exit(1)
    sys.exit(0)
