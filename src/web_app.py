"""量化平台 Web 看板"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import hmac
import threading
from functools import wraps
from datetime import datetime
import pymysql
from flask import Flask, render_template, jsonify, request, send_from_directory
from config import DASHBOARD_PORT, MYSQL_CONFIG, LOGS_DIR, MODELS

# 日志路径改为基于 BASE_DIR 推导（原先写死 D:/ML_Projects/...，容器内全 404）
LOG_PATH = os.path.join(LOGS_DIR, "pipeline_log.json")
from src.model_manager import (get_model_history, get_active_model, init_model_table,
                               get_pending_models, approve_model, reject_model,
                               get_approval_log, active_model_state, version_row_counts)
from src.pipeline_tracker import get_recent_runs

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard"))


# ===== 写接口鉴权 =====
# 原先 /api/approve、/api/reject 完全裸奔 —— 任何人可替换生产模型。
# 策略：fail-closed —— 未配置密钥时拒绝全部写请求，而不是放行。
WRITE_API_KEY = os.environ.get("QUANT_WRITE_API_KEY", "")
# 读接口默认公开（看板本地可用性）；设了 QUANT_READ_API_KEY 则要求鉴权。
READ_API_KEY = os.environ.get("QUANT_READ_API_KEY", "")


def _key_matches(expected):
    """恒定时间比较，防时序侧信道。"""
    provided = request.headers.get("X-API-Key", "")
    if not provided:
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            provided = auth[7:]
    return bool(provided) and hmac.compare_digest(provided, expected)


def require_key(scope="write"):
    """scope: "write"（审批类写接口，强制）/ "read"（可选）。"""
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            expected = WRITE_API_KEY if scope == "write" else READ_API_KEY
            if not expected:
                if scope == "write":
                    return jsonify({
                        "error": "服务端未配置 QUANT_WRITE_API_KEY，已拒绝全部写请求（fail-closed）",
                        "how": "在环境变量中设置 QUANT_WRITE_API_KEY 后重启",
                    }), 503
                return fn(*args, **kwargs)
            if not _key_matches(expected):
                return jsonify({"error": "未授权"}), 401
            return fn(*args, **kwargs)
        return wrapper
    return deco


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ico_name = "quantflow_ink.ico" if os.path.exists(os.path.join(root_dir, "quantflow_ink.ico")) else "quantflow.ico"
    res = send_from_directory(root_dir, ico_name, mimetype="image/vnd.microsoft.icon")
    res.headers["Cache-Control"] = "no-cache, must-revalidate"
    return res


@app.route("/favicon.png")
def favicon_png():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = send_from_directory(root_dir, "quantflow.png", mimetype="image/png")
    res.headers["Cache-Control"] = "no-cache, must-revalidate"
    return res


# ===== 失败三态与读接口共用件（REQ-20260925-069）=====
# 「查不了」和「没有」是两件事。旧写法这四个读接口一个 try 都没有：DB 挂了给 Flask 裸 500
# （HTML 错误页），前端 `catch(e){}` 空吞 → 卡片停在旧值或 `--`，读者把它读成"库里就没有"。
_DB_ERRORS = (pymysql.MySQLError, OSError)


def _fail(e):
    """异常 → 不说谎的响应：DB 类算"查不了"，其余才算"服务自己的错"。"""
    if isinstance(e, _DB_ERRORS):
        return jsonify({"error": f"查不了：数据库不可用（{type(e).__name__}: {e}）",
                        "reason": "db_unavailable"}), 503
    return jsonify({"error": f"服务内部错误（{type(e).__name__}: {e}）",
                    "reason": "internal_error"}), 500


def _iso(v):
    """日期/时间一律 ISO 字符串（Flask 默认把 date 序列化成 RFC-822 GMT，读者没法核对数据时间）。"""
    return v.isoformat() if hasattr(v, "isoformat") else v


def _plain(row):
    """一行记录 → 可 JSON 化的标量（Decimal 转 float、日期转 ISO），原地改并返回。"""
    for k, v in row.items():
        if hasattr(v, "isoformat"):
            row[k] = v.isoformat()
        elif hasattr(v, "__float__") and not isinstance(v, (int, float, bool)):
            row[k] = float(v)
    return row


def _latest_log():
    """读流水线日志的最后一条，返回 (记录 或 None, 错误响应 或 None)。

    三种"没有"分开：文件不在 = 从未跑过；文件在但列表为空 = 跑过没落出记录；
    读不动/JSON 半损坏 = **数据面坏了**（旧写法在这里直接抛栈变裸 500，
    前端把 500 念成"暂无预测数据"，等于把坏掉的说成没跑过）。
    """
    if not os.path.exists(LOG_PATH):
        return None, (jsonify({"error": "还没有任何流水线运行记录（日志文件不存在）",
                               "reason": "no_run_yet"}), 404)
    try:
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            logs = json.load(f)
    except (ValueError, OSError) as e:
        return None, (jsonify({"error": f"流水线日志读不了（{type(e).__name__}: {e}）"
                                        f" —— 文件在 {LOG_PATH}",
                                "reason": "source_unavailable"}), 503)
    if not logs:
        return None, (jsonify({"error": "流水线日志是空列表（跑过但一条都没落下来）",
                               "reason": "empty_log"}), 404)
    return logs[-1], None


@app.route("/api/health")
def api_health():
    """健康检查：DB 连通 + 最近一次 pipeline 运行时间（与其它服务 /api/health 同构）"""
    from datetime import date

    sources = []
    db_ok = True
    try:
        import pymysql
        conn = pymysql.connect(**MYSQL_CONFIG)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM model_versions")
        n_rows = cur.fetchone()[0]
        cur.execute("SELECT COUNT(DISTINCT version) FROM model_versions")
        n_versions = cur.fetchone()[0]
        # 行数 != 版本数 = 有版本号被多行共用（旧版秒级版本号在同一秒存了 4~6 个模型）。
        # 这是台账身份故障，属警告档：按 AGENTS §5 走琥珀/灰语义，不占涨跌红绿。
        cur.execute("SELECT COUNT(*) FROM (SELECT version FROM model_versions "
                    "GROUP BY version HAVING COUNT(*) > 1) t")
        n_clash = cur.fetchone()[0]
        cur.execute("SELECT MAX(finished_at) FROM pipeline_runs")
        last_run = cur.fetchone()[0]
        conn.close()
        if last_run is not None:
            age_days = (date.today() - last_run.date()).days
            status = "fresh" if age_days <= 7 else ("stale" if age_days <= 60 else "empty")
            sources.append({"label": "最近流水线运行", "human": f"{age_days} 天前", "status": status})
        else:
            sources.append({"label": "最近流水线运行", "human": "从未运行", "status": "empty"})
        sources.append({
            "label": "模型台账",
            "human": (f"{n_rows} 行记录 / {n_versions} 个版本号"
                      + (f"，其中 {n_clash} 个号被多行共用" if n_clash else "")),
            "status": "stale" if n_clash else "fresh",
            "rows": n_rows, "versions": n_versions, "shared_versions": n_clash,
        })
    except Exception as e:
        db_ok = False
        sources.append({"label": "数据库", "human": f"不可用: {e}", "status": "empty"})
    return jsonify({
        "service": "quant-platform",
        "db_ok": db_ok,
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sources": sources,
    })


@app.route("/api/models")
def api_models():
    """模型版本历史。每行带 `version_rows`：这个版本号被几行共用（=1 才是"一号一模型"）。"""
    try:
        history = get_model_history(20)
        counts = version_row_counts()
    except Exception as e:
        return _fail(e)
    # 存量有 4 个版本号被 4~6 行共用（旧版秒级版本号在同一秒里存了 6 个不同模型）。
    # 不标出来的话，界面就是把 6 行印成"6 个可以分别批准的模型"，而按号批准会一次上线 6 个。
    for h in history:
        h["version_rows"] = counts.get(h.get("version"), 0)
        _plain(h)
    return jsonify(history)


@app.route("/api/active")
def api_active():
    """当前线上模型：**六态分开说**（旧写法四种"没有"全塌成同一条 No active model）。"""
    try:
        state, info, _data = active_model_state()
    except Exception as e:
        return _fail(e)

    if state == "active":
        body = _plain(dict(info))
        body["state"] = "active"
        body["level"] = "ok"
        warns = []
        if (info.get("active_rows") or 0) > 1:
            warns.append(f"同时有 {info['active_rows']} 行处于激活态，这里按 created_at、id 倒序取的第一行"
                         "（真正上线哪一个不该由平手决定）")
        if (info.get("version_rows") or 0) > 1:
            warns.append(f"版本号 {info['version']} 对应 {info['version_rows']} 行记录，"
                         "它们共用同一个模型文件，`model_name` 只有一个是真的")
        if warns:
            body["level"] = "warn"
            body["warning"] = "；".join(warns)
        return jsonify(body)

    # 只拼命中的那一支：写成 dict 字面量会让每个分支的 f-string 都提前求值，
    # 而未走到的分支读的字段（id / model_path）在缺席态里根本不存在 → KeyError。
    if state == "no_rows":
        msg, level = ("模型台账是空的（model_versions 0 行）——这套流水线还没训出过任何东西", "warn")
    elif state == "none_approved":
        msg, level = (f"没有线上模型：库里 {info['total_rows']} 行记录**全是待审批**，"
                      f"一条都没批准过（审批闸门在生效，不是坏了）", "warn")
    elif state == "approved_not_active":
        msg, level = (f"没有激活的模型：{info['approved']} 个版本已批准，"
                      f"但当前没有一个处于激活态（多半是被停用过或手工改过库）", "warn")
    elif state == "active_file_missing":
        msg, level = (f"激活记录在（#{info['id']} 版本 {info['version']}），"
                      f"但它指向的模型文件不在：{info.get('model_path') or '（字段为空）'}", "fault")
    elif state == "active_unreadable":
        msg, level = (f"激活记录在（#{info['id']} 版本 {info['version']}），"
                      f"但模型文件读不出来：{info['load_error']}", "fault")
    else:
        msg, level = f"未知的线上模型状态 {state}", "fault"
    # no_rows 那一档 info 就是 None（表是空的，没有分母可报），dict(None) 会炸成 500
    return jsonify({"error": msg, "state": state, "level": level,
                    "reason": state, "counts": _plain(dict(info or {}))}), 404


@app.route("/api/predictions")
def api_predictions():
    """最新预测与回测。首屏那四个数字的**出处**也在这里：什么时候跑的、截面是哪天、
    是哪个模型的权重——版本号撞过号的话必须点名，否则"最优模型 决策树"这行字是查不到实体的。
    """
    latest, err = _latest_log()
    if err:
        return err
    preds = latest.get("latest_predictions", [])
    dates = sorted({str(p.get("trade_date")) for p in preds if p.get("trade_date")})
    version = latest.get("version", "")
    body = {
        "time": latest.get("time", ""),
        "best_model": latest.get("best_model", ""),
        "best_auc": latest.get("best_auc", 0),
        "version": version,
        "predictions": preds,
        "risk_summary": latest.get("risk_summary", {}),
        # None = 旧日志没有这个字段 / 本轮没算出来；[] = 算过且今天没有触发
        "risk_list": latest.get("risk_list"),
        "backtest": latest.get("backtest", {}),
        "cross_entropy": latest.get("cross_entropy", {}),
        "signal_dates": dates,
        "models_in_run": len(latest.get("all_results", {}) or {}),
    }
    try:
        run_dt = datetime.fromisoformat(str(latest.get("time", ""))[:19])
        body["run_age_days"] = (datetime.now() - run_dt).days
    except ValueError:
        body["run_age_days"] = None          # 时间戳读不出来就说读不出来，不猜"今天"
    try:
        body["version_rows"] = version_row_counts().get(version, 0)
    except Exception as e:
        body["version_rows"] = None
        body["version_rows_error"] = f"查不了（{type(e).__name__}）"
    if (body["version_rows"] or 0) > 1:
        body["level"] = "warn"
        body["identity_warning"] = (
            f"这份输出记的版本号 {version} 在 model_versions 里对应 {body['version_rows']} 行"
            f"（同一次流水线在同一秒存了 {body['version_rows']} 个不同模型、"
            "共用同一个 pkl 文件），"
            f"所以「{body['best_model']} AUC={body['best_auc']}」指不到一个确定的权重文件")
    else:
        body["level"] = "ok"
    return jsonify(body)


@app.route("/api/backtest")
def api_backtest():
    """回测详情（读不到时三态分明，不再把"坏了"回成空对象）"""
    latest, err = _latest_log()
    if err:
        return err
    bt = latest.get("backtest", {})
    if not bt:
        return jsonify({"error": "这一轮流水线跑完了，但没有回测结果",
                        "reason": "no_backtest_in_run"}), 404
    return jsonify(bt)


def _best_key_of(best_model, fi_keys):
    """把日志里的 `best_model`（显示名）反查成 feature_importance 的键。

    日志里两种写法都出现过（`'随机森林'` 与 `'RandomForest'`），所以先按显示名精确匹配，
    再按"去掉下划线/空格并小写"的归一化名匹配。**匹配不到就返回 None** ——
    宁可界面说"认不出哪个是线上模型"，也不许替它挑一个（REQ-069 §7 那条"硬选 xgboost"
    就是这么来的）。
    """
    if not best_model:
        return None
    for k in fi_keys:
        if MODELS.get(k, {}).get("name") == best_model:
            return k
    def norm(s):
        return str(s).replace("_", "").replace(" ", "").lower()
    for k in fi_keys:
        if norm(k) == norm(best_model) or norm(MODELS.get(k, {}).get("name", "")) == norm(best_model):
            return k
    return None


def _featimp_envelope(latest):
    """成功分支的信封：模型字典 + **这批数据出自哪一轮、该看哪个模型**。

    原先这里返回裸 `{模型键: [特征…]}`，前端无从知道哪个键对应胜出的模型，
    只能写死优先 xgboost（实测现网 `best_model='随机森林'` 时界面顶部却写 XGBOOST）。
    `models_without_importance` 单独给：`all_results` 里有、`feature_importance` 里没有的
    那些模型（现网实测是 `lstm`/`transformer`）——不说这句，"只有 4 个模型有重要性"
    会被读成"只训了 4 个模型"。
    """
    fi = latest.get("feature_importance") or {}
    keys = list(fi.keys())
    best_model = latest.get("best_model", "")
    return {
        "models": fi,
        "best_model": best_model,
        "best_key": _best_key_of(best_model, keys),
        "version": latest.get("version", ""),
        "run_time": latest.get("time", ""),
        "models_without_importance": [k for k in (latest.get("all_results") or {}) if k not in fi],
    }


@app.route("/api/feature-importance")
def api_feature_importance():
    """特征重要性（三态分明：日志坏掉 ≠ 这一轮没有 ≠ 这个模型没有重要性）"""
    latest, err = _latest_log()
    if err:
        return err
    fi = latest.get("feature_importance", {})
    if not fi:
        return jsonify({"error": "这一轮跑完了，但没有落特征重要性数据",
                        "reason": "no_feature_importance_in_run"}), 404
    return jsonify(_featimp_envelope(latest))


@app.route("/api/pending")
def api_pending():
    """待审批列表（审批闸门）。每行带 `version_rows` / `approvable`：
    号对应几行、按号批准安不安全——不对应一行的号**批准一次会上线 N 个模型**。
    """
    try:
        rows = get_pending_models(20)
        counts = version_row_counts()
    except Exception as e:
        return _fail(e)
    for r in rows:
        r["version_rows"] = counts.get(r.get("version"), 0)
        r["approvable"] = r["version_rows"] == 1
        _plain(r)
    return jsonify(rows)


def _target_from_body(data):
    """从请求体里取"处理哪一条"：优先 id，其次 version（两者都没有 → None）。"""
    row_id = data.get("id")
    if row_id not in (None, "", 0, "0"):
        try:
            return int(row_id), None
        except (TypeError, ValueError):
            return "bad_id", None
    version = (data.get("version") or "").strip()
    return (None, version) if version else (None, None)


@app.route("/api/approve", methods=["POST"])
@require_key("write")
def api_approve():
    """批准**一条**模型记录并上线。body: {"id": N} 或 {"version": "...", "notes": "..."}。

    只给 version 而它对应多行时不再"猜第一个 / 改全部"——返回 400 并把每行 id+名字点出来。
    """
    data = request.get_json(silent=True) or {}
    row_id, version = _target_from_body(data)
    if row_id == "bad_id":
        return jsonify({"error": "id 必须是整数"}), 400
    if row_id is None and version is None:
        return jsonify({"error": "缺少 id 或 version"}), 400
    try:
        hit = approve_model(version or "", operator="web",
                            notes=data.get("notes", ""), row_id=row_id)
    except ValueError as e:
        return jsonify({"error": str(e), "reason": "target_not_unique"}), 400
    except Exception as e:
        return _fail(e)
    return jsonify({"ok": True, "id": hit, "version": version or "", "action": "approved"})


@app.route("/api/reject", methods=["POST"])
@require_key("write")
def api_reject():
    """驳回**一条**模型记录。body: {"id": N} 或 {"version": "...", "reason": "..."}。"""
    data = request.get_json(silent=True) or {}
    row_id, version = _target_from_body(data)
    if row_id == "bad_id":
        return jsonify({"error": "id 必须是整数"}), 400
    if row_id is None and version is None:
        return jsonify({"error": "缺少 id 或 version"}), 400
    try:
        hit = reject_model(version or "", reason=data.get("reason", ""),
                           operator="web", row_id=row_id)
    except ValueError as e:
        return jsonify({"error": str(e), "reason": "target_not_unique"}), 400
    except Exception as e:
        return _fail(e)
    return jsonify({"ok": True, "id": hit, "version": version or "", "action": "rejected"})


# 流水线并发锁：防止定时器与手动触发同时跑两份（daily_pipeline 全程写库/写模型版本）
_pipeline_lock = threading.Lock()


@app.route("/api/run_pipeline", methods=["POST"])
@require_key("write")
def api_run_pipeline():
    """触发每日量化流水线（供 CloudBase 定时函数调用）。

    daily_pipeline 跑一次可能数分钟，不能阻塞 HTTP 请求 → 丢进后台线程，立即返 202。
    用 _pipeline_lock 防并发重入；skip_fetch 可由 body 控制（数据已最新时省抓取）。
    """
    if not _pipeline_lock.acquire(blocking=False):
        return jsonify({"error": "流水线正在运行，请稍后", "status": "running"}), 409

    data = request.get_json(silent=True) or {}
    skip_fetch = bool(data.get("skip_fetch", False))

    def _job():
        try:
            from src.daily_pipeline import run_full_pipeline
            run_full_pipeline(skip_fetch=skip_fetch)
        except Exception as e:
            print(f"[run_pipeline] 失败: {e}")
        finally:
            _pipeline_lock.release()

    threading.Thread(target=_job, daemon=True).start()
    return jsonify({"ok": True, "status": "started", "skip_fetch": skip_fetch}), 202


@app.route("/api/approvals")
def api_approvals():
    """审批操作日志（审计）"""
    rows = get_approval_log(50)
    for r in rows:
        for k, v in r.items():
            if hasattr(v, "isoformat"):
                r[k] = v.isoformat()
    return jsonify(rows)


@app.route("/api/pipeline-runs")
def api_pipeline_runs():
    """最近几次流水线执行记录（每步耗时/状态/产出）"""
    runs = get_recent_runs(3)
    for run in runs:
        for s in run["steps"]:
            for k, v in s.items():
                if hasattr(v, "isoformat"):
                    s[k] = v.isoformat()
                elif hasattr(v, "__float__"):
                    s[k] = float(v)
    return jsonify(runs)


@app.route("/api/compare")
def api_compare():
    """获取模型对比数据"""
    history = get_model_history(50)
    comparison = {}
    for h in history:
        name = h.get("model_name", "unknown")
        if name not in comparison:
            comparison[name] = []
        comparison[name].append({
            "version": h.get("version", ""),
            "auc": float(h.get("auc", 0)) if h.get("auc") else 0,
            "accuracy": float(h.get("accuracy", 0)) if h.get("accuracy") else 0,
            "f1": float(h.get("f1_score", 0)) if h.get("f1_score") else 0,
            "date": h.get("created_at", "").isoformat() if hasattr(h.get("created_at", ""), "isoformat") else str(h.get("created_at", "")),
        })
    return jsonify(comparison)


@app.route("/api/signals/moml")
def api_moml_signals():
    """获取 墨.ML (8800) 的最新跨截面多因子优选标的与预测信号。"""
    try:
        from shared.signal_bridge import get_moml_signals
        res = get_moml_signals()
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e), "signals": []}), 500


@app.route("/api/signals/moml/backtest", methods=["POST"])
def api_moml_backtest():
    """对 墨.ML 推荐的股票组合进行 QuantFlow 模拟回测与风控指标评测。"""
    try:
        from shared.signal_bridge import get_moml_signals, run_portfolio_backtest
        data = request.get_json(silent=True) or {}
        signals = data.get("signals")
        if not signals:
            signals = get_moml_signals().get("signals", [])
        days = int(data.get("days", 60))
        res = run_portfolio_backtest(signals, days=days)
        return jsonify(res)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ===== 跨应用连桥接口（墨.ML 8800 双向互通） =====

@app.route("/api/bridge/moml/status")
def api_bridge_moml_status():
    """获取 墨.ML 中枢 (8800) 运行状态与服务矩阵。"""
    try:
        from shared.signal_bridge import get_moml_hub_status
        return jsonify(get_moml_hub_status())
    except Exception as e:
        return jsonify({"online": False, "error": str(e)}), 200


@app.route("/api/bridge/moml/launch", methods=["POST"])
def api_bridge_moml_launch():
    """跨应用呼出或静默唤起 墨.ML 独立客户端。"""
    try:
        from shared.signal_bridge import launch_or_focus_moml
        res = launch_or_focus_moml()
        return jsonify(res)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/bridge/moml/paper", methods=["GET"])
def api_bridge_moml_paper():
    """获取 墨.ML QuantOS 模拟盘当前持仓与资产信息。"""
    try:
        from shared.signal_bridge import get_moml_paper_portfolio
        return jsonify(get_moml_paper_portfolio())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/bridge/moml/push-paper", methods=["POST"])
def api_bridge_moml_push_paper():
    """将 QuantFlow / 墨.ML 优选组合推送到 墨.ML QuantOS 模拟盘建仓。"""
    try:
        from shared.signal_bridge import push_signals_to_moml_paper, get_moml_signals
        data = request.get_json(silent=True) or {}
        signals = data.get("signals")
        if not signals:
            signals = get_moml_signals().get("signals", [])
        total_amount = float(data.get("amount", 200000))
        res = push_signals_to_moml_paper(signals, total_amount=total_amount)
        return jsonify(res)
    except Exception as e:
        return jsonify({"status": "failed", "error": str(e)}), 500


@app.route("/api/bridge/moml/paper-cycle", methods=["POST"])
def api_bridge_moml_paper_cycle():
    """在 QuantFlow 端一键触发 墨.ML QuantOS 模拟盘的最新收盘价盯市与结算。"""
    try:
        from shared.signal_bridge import paper_cycle_moml
        return jsonify(paper_cycle_moml())
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/bridge/moml/paper-sell", methods=["POST"])
def api_bridge_moml_paper_sell():
    """在 QuantFlow 端对 墨.ML QuantOS 模拟盘指定标的下达卖出平仓委托。"""
    try:
        from shared.signal_bridge import paper_order_moml
        data = request.get_json(silent=True) or {}
        code = data.get("code")
        qty = int(data.get("qty", 100))
        if not code:
            return jsonify({"ok": False, "error": "缺少 code 参数"}), 400
        return jsonify(paper_order_moml(code=code, side="sell", qty=qty))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/bridge/moml/paper-reset", methods=["POST"])
def api_bridge_moml_paper_reset():
    """在 QuantFlow 端重置 墨.ML QuantOS 模拟盘账户本金。"""
    try:
        from shared.signal_bridge import paper_reset_moml
        return jsonify(paper_reset_moml())
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/bridge/moml/agent-research", methods=["POST"])
def api_bridge_moml_agent_research():
    """调度 墨.ML 8800 的多 Agent 投研议会 (DeepSeek / Agnes / Jev 等) 对标的进行多模型共识评估。"""
    try:
        from shared.signal_bridge import run_moml_agent_research
        data = request.get_json(silent=True) or {}
        code = data.get("code") or "600519"
        note = data.get("note") or ""
        return jsonify(run_moml_agent_research(code, note))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# =========================================================================
# 集群多应用生态互联与深度穿透接口 (Ecosystem Hub API)
# =========================================================================

@app.route("/api/ecosystem/radar", methods=["GET"])
def api_ecosystem_radar():
    """并发巡检全部 8 大子系统微服务，获取全景生态雷达状态与延迟指标。"""
    try:
        from shared.ecosystem_hub import get_ecosystem_radar
        timeout = float(request.args.get("timeout", 0.4))
        return jsonify(get_ecosystem_radar(timeout=timeout))
    except Exception as e:
        return jsonify({"error": str(e), "total": 8, "services": []}), 500


@app.route("/api/ecosystem/dossier/<code>", methods=["GET"])
def api_ecosystem_dossier(code):
    """跨子系统聚合生成 360° 股票全景档案（行情+财报+知识图谱+AI信号+模拟盘+直达链接）。"""
    try:
        from shared.ecosystem_hub import get_stock_dossier
        return jsonify(get_stock_dossier(code))
    except Exception as e:
        return jsonify({"error": str(e), "code": code}), 500


@app.route("/api/ecosystem/ask", methods=["POST"])
def api_ecosystem_ask():
    """跨应用智能投研问答（透传 RAG 5679，离线兜底本地概念库与审计数据库）。"""
    try:
        from shared.ecosystem_hub import ask_ecosystem
        data = request.get_json(silent=True) or {}
        question = data.get("question") or data.get("query") or ""
        if not question:
            return jsonify({"error": "缺少 question 参数"}), 400
        return jsonify(ask_ecosystem(question))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ecosystem/launch/<app_id>", methods=["POST"])
def api_ecosystem_launch(app_id):
    """跨应用调度拉起或聚焦指定子系统窗口。"""
    try:
        from shared.ecosystem_hub import launch_ecosystem_app
        return jsonify(launch_ecosystem_app(app_id))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# =========================================================================
# 三大机构级量化进阶 API (Circuit Breaker / Orthogonal Heatmap / Backtest)
# =========================================================================

@app.route("/api/risk/circuit-breaker", methods=["GET"])
def api_risk_circuit_breaker_status():
    """获取 SRE 全天候智能熔断风控状态与安全闭锁门禁指标"""
    try:
        from quant_service import cb_service
        return jsonify(cb_service.get_status())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/risk/circuit-breaker/evaluate", methods=["POST"])
def api_risk_circuit_breaker_evaluate():
    """风控压力测试评估或实时回撤输入推进状态机"""
    try:
        from quant_service import cb_service
        data = request.get_json(silent=True) or {}
        drawdown = float(data.get("drawdown", 0.0))
        drift = float(data.get("drift", 0.0))
        info = data.get("info", {})
        return jsonify(cb_service.evaluate(drawdown, drift, info))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/risk/circuit-breaker/reset", methods=["POST"])
def api_risk_circuit_breaker_reset():
    """SRE 风控主管人工审核解锁硬熔断"""
    try:
        from quant_service import cb_service
        data = request.get_json(silent=True) or {}
        operator = data.get("operator", "RiskAdmin")
        memo = data.get("memo", "人工复核风控指标正常，解除熔断闭锁")
        return jsonify(cb_service.manual_reset(operator, memo))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/risk/circuit-breaker/config", methods=["POST"])
def api_risk_circuit_breaker_config():
    """动态更新熔断状态机阈值与回滞耐心周期"""
    try:
        from quant_service import cb_service
        data = request.get_json(silent=True) or {}
        return jsonify(cb_service.update_thresholds(
            warn_drawdown=data.get("warn_drawdown"),
            halt_drawdown=data.get("halt_drawdown"),
            warn_drift=data.get("warn_drift"),
            halt_drift=data.get("halt_drift"),
            recovery_drawdown=data.get("recovery_drawdown"),
            recovery_patience_periods=data.get("recovery_patience_periods")
        ))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/factors/orthogonal-matrix", methods=["GET"])
def api_factors_orthogonal_matrix():
    """获取因子共线性相关矩阵 vs Löwdin 对称正交化热力图与条件数改善"""
    try:
        from quant_service import compute_factor_orthogonal_matrix
        group = request.args.get("group", "core_momentum")
        factors_arg = request.args.get("factors")
        custom_factors = [f.strip() for f in factors_arg.split(",") if f.strip()] if factors_arg else None
        return jsonify(compute_factor_orthogonal_matrix(group=group, custom_factors=custom_factors))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/backtest/custom", methods=["POST"])
def api_backtest_custom():
    """实时交互式单标的/多周期动态策略回测仿真引擎"""
    try:
        from quant_service import run_interactive_backtest
        data = request.get_json(silent=True) or {}
        code = data.get("code") or "600519"
        days = int(data.get("days", 120))
        strategy = data.get("strategy", "ma_cross")
        stop_loss = float(data.get("stop_loss", -0.05))
        take_profit = float(data.get("take_profit", 0.10))
        capital = float(data.get("initial_capital", 1000000.0))
        commission = float(data.get("commission", 0.001))
        slippage = float(data.get("slippage", 0.0005))
        max_pos = float(data.get("max_position_pct", 0.90))

        result = run_interactive_backtest(
            code=code,
            days=days,
            strategy=strategy,
            stop_loss=stop_loss,
            take_profit=take_profit,
            initial_capital=capital,
            commission=commission,
            slippage=slippage,
            max_position_pct=max_pos
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/regime/current", methods=["GET"])
def api_regime_current():
    """获取宏观市场状态机识别结果与自适应风控配置"""
    try:
        from market_regime import detect_market_regime
        symbols_arg = request.args.get("symbols")
        symbols = [s.strip() for s in symbols_arg.split(",") if s.strip()] if symbols_arg else None
        days = int(request.args.get("days", 180))
        return jsonify(detect_market_regime(symbols=symbols, lookback_days=days))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/portfolio/optimize", methods=["POST"])
def api_portfolio_optimize():
    """机构级投资组合权重优化 (Risk Parity / Max Sharpe / Black-Litterman / Equal Weight)"""
    try:
        from portfolio_optimizer import optimize_portfolio
        data = request.get_json(silent=True) or {}
        codes = data.get("codes", ["600519", "601318", "000858"])
        method = data.get("method", "risk_parity")
        lookback_days = int(data.get("lookback_days", 120))
        max_w = float(data.get("max_weight", 0.40))
        min_w = float(data.get("min_weight", 0.02))
        rf = float(data.get("risk_free_rate", 0.02))
        agent_views = data.get("agent_views")
        ret_override = data.get("expected_returns_override")

        return jsonify(optimize_portfolio(
            codes=codes,
            method=method,
            lookback_days=lookback_days,
            max_weight=max_w,
            min_weight=min_w,
            risk_free_rate=rf,
            agent_views=agent_views,
            expected_returns_override=ret_override
        ))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/pipeline/scheduler", methods=["GET"])
def api_pipeline_scheduler_status():
    """获取流水线自动化调度器与看门狗状态"""
    try:
        from pipeline_scheduler import global_scheduler
        return jsonify(global_scheduler.get_status_dict())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/pipeline/scheduler/trigger", methods=["POST"])
def api_pipeline_scheduler_trigger():
    """一键异步触发流水线全流程执行"""
    try:
        from pipeline_scheduler import global_scheduler
        data = request.get_json(silent=True) or {}
        skip_fetch = bool(data.get("skip_fetch", False))
        return jsonify(global_scheduler.trigger_now(skip_fetch=skip_fetch))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/research/showcase")
def research_showcase():
    """科研级机器学习与 SHAP 可解释性全景大盘 (ml-shap-scientific-suite)"""
    base = os.environ.get("QUANT_BASE_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_dir = os.path.join(os.path.dirname(base), "ml-shap-scientific-suite", "output_figures")
    if os.path.exists(os.path.join(target_dir, "RESEARCH_SHOWCASE.html")):
        return send_from_directory(target_dir, "RESEARCH_SHOWCASE.html")
    return jsonify({"error": "未找到科研大盘文件", "path": target_dir}), 404


@app.route("/api/sentiment/analyze", methods=["POST"])
def api_sentiment_analyze():
    """实时金融新闻舆情与公告大模型情绪量化打分 (financial-news-sentiment / ModelScope Qwen)"""
    try:
        from llm_sentiment import llm_sentiment_batch
        data = request.get_json(silent=True) or {}
        news_list = data.get("texts") or data.get("news") or []
        if isinstance(news_list, str):
            news_list = [news_list]
        if not news_list:
            news_list = [
                "贵州茅台今日发布最新财报，第三季度净利润同比增长超预期，分红方案稳健",
                "受宏观周期与海外需求疲软影响，行业订单量同比承压下滑",
                "央行降准0.5个百分点，向市场释放中长期流动性约1万亿元，利好金融与实体经济"
            ]
        scores = llm_sentiment_batch(news_list)
        results = []
        for text, score in zip(news_list, scores):
            direction = "看多/利好" if score > 0.2 else "看空/利空" if score < -0.2 else "中性"
            results.append({
                "text": text,
                "score": score,
                "direction": direction
            })
        return jsonify({
            "ok": True,
            "count": len(results),
            "average_score": round(sum(scores) / max(len(scores), 1), 4),
            "results": results
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500





if __name__ == "__main__":
    init_model_table()
    # 监听地址：容器必须 0.0.0.0 才能接外部流量（原先写死 127.0.0.1 会导致 CloudBase 流量进不来）。
    # 但本机有公网 IP，本地启动必须 HOST=127.0.0.1，否则看板直接暴露到公网 —— start.bat 已设置。
    # 安全性不再靠监听地址独担，改由 require_key 的写接口鉴权 + 网关承担。
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT") or DASHBOARD_PORT)
    print(f"量化平台看板启动: http://{host}:{port}  (写接口鉴权: {'开' if WRITE_API_KEY else '未配置-拒绝写请求'})")
    app.run(host=host, port=port, debug=False, use_reloader=False)
