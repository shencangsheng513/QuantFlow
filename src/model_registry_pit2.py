"""跨平台模型登记适配层：把「墨.ML 训练中心」产出的 pit2 横截面部署登记进共享 model_versions 表。

为什么单独一个文件而不复用 model_manager.save_model_version()：
  save_model_version() 的签名绑死 quant-platform 自己的分类流水线——它要
  (model_obj, scaler, train_df, val_df, test_df)，会把模型**重新 pickle** 进本平台的
  MODELS_DIR，并从三张 df 里现算 accuracy/precision/recall/f1/auc。
  pit2 是横截面（GradientBoostingClassifier 出分数 → 每日中位数分多空），只有
  IC/ICIR/方向命中率，**没有也不该有 sklearn 分类指标**（#12/#17 生存者偏差前提另说）。
  硬塞进 save_model_version 会以偏概全、污染表语义（REQ-20260919-001 §7.1 已记该偏差）。

本适配层遵守三条：
  1. 不改表结构（沿用既有列 + status 迁移）；
  2. 分类指标列一律 NULL（不拿 dir_acc 冒充 accuracy），横截面指标进 params_json.metrics；
  3. status='pending' + is_active=FALSE——尊重审批闸门，绝不自动上线。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json  # noqa: E402
import pymysql  # noqa: E402
from datetime import datetime  # noqa: E402

from config import MYSQL_CONFIG  # noqa: E402
from model_manager import init_model_table  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DEPLOY_DIR = os.path.join(_ROOT, "stock-predictor", "output", "pit2_deploy")


def register_pit2_deploy(deploy_dir=DEFAULT_DEPLOY_DIR, notes=""):
    """读 pit2 部署工件，向 model_versions 登记一行 pending。返回 version；缺工件抛错不静默。"""
    meta_p = os.path.join(deploy_dir, "metadata.json")
    bt_p = os.path.join(deploy_dir, "backtest_report.json")
    joblib_p = os.path.join(deploy_dir, "model.joblib")
    for p in (meta_p, bt_p, joblib_p):
        if not os.path.exists(p):
            raise FileNotFoundError(f"pit2 部署工件缺失，无法登记：{p}")

    with open(meta_p, encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(bt_p, encoding="utf-8") as fh:
        bt = json.load(fh)

    version = f"pit2-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    feature_cols = meta.get("feature_list", [])

    metrics = {
        "oos_ic": meta.get("oos_ic"),
        "oos_icir": meta.get("oos_icir"),
        "oos_dir_acc": meta.get("oos_dir_acc"),
        "oos_base_rate": meta.get("oos_base_rate"),
        "full_fit_ic": meta.get("full_fit_ic"),
        "gross_annualized_approx": bt.get("gross_annualized_approx"),
        "net_annualized_approx": bt.get("net_annualized_approx"),
    }
    params = {
        "source": "墨.ML 训练中心 · pit2 横截面部署",
        "model": meta.get("model"),
        "target": meta.get("target"),
        "score_kind": meta.get("score_kind"),
        "direction_threshold": meta.get("direction_threshold"),
        "top_n_default": meta.get("top_n_default"),
        "cost_assumption": bt.get("cost_assumption"),
        "reference_capacity": bt.get("reference_capacity"),
        "n_test_days": bt.get("n_test_days"),
        "avg_universe_size": bt.get("avg_universe_size"),
        "metrics": metrics,
        "metric_note": "横截面 IC/ICIR/方向命中率见 metrics；分类列(accuracy/auc…)不适用故留 NULL",
    }
    default_notes = ("墨.ML 训练中心登记的横截面实验（非 quant-platform 分类流水线）。"
                     "引用必带生存者偏差前提（缺陷 #12/#17）：年化近似为毛/生存者偏差口径，非真实 alpha。")
    full_notes = (notes + "\n" if notes else "") + default_notes

    init_model_table()
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    try:
        # 分类指标列显式 NULL（不造假）；数据区间只有 end（无 val / 无 train_start），其余留 NULL。
        cursor.execute("""
            INSERT INTO model_versions (
                version, model_type, model_name, train_samples, val_samples, test_samples,
                feature_count, train_start, train_end, val_start, val_end, test_start, test_end,
                accuracy, precision_score, recall_score, f1_score, auc,
                val_accuracy, val_auc, train_date, model_path, params_json, notes,
                status, is_active
            ) VALUES (
                %s, %s, %s, %s, NULL, %s,
                %s, NULL, %s, NULL, NULL, NULL, %s,
                NULL, NULL, NULL, NULL, NULL,
                NULL, NULL, %s, %s, %s, %s, 'pending', FALSE
            )
        """, (
            version,
            "pit2_xs_neutral",
            "墨.ML 训练中心 · 横截面 pit2",
            meta.get("n_train"),
            meta.get("n_test"),
            len(feature_cols),
            meta.get("train_end_date"),
            meta.get("test_end_date"),
            datetime.now(),
            os.path.abspath(joblib_p),
            json.dumps(params, ensure_ascii=False),
            full_notes,
        ))
        conn.commit()
    finally:
        cursor.close()
        conn.close()

    print(f"  pit2 实验已登记为 {version}（status=pending，未激活；指标进 params_json.metrics）")
    return version


def list_pit2_versions(limit=20):
    """只读：列出登记进 model_versions 的 pit2 横截面实验（version LIKE 'pit2-%'）。

    展平 params_json.metrics 便于面板直接显示；解析失败也不让整行丢（metrics 留空）。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    try:
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute(
            "SELECT version, model_name, train_end, test_end, feature_count, "
            "status, is_active, train_date, model_path, params_json, notes "
            "FROM model_versions WHERE version LIKE 'pit2-%%' "
            "ORDER BY created_at DESC LIMIT %s", (int(limit),))
        rows = cursor.fetchall()
        cursor.close()
    finally:
        conn.close()
    out = []
    for r in rows:
        metrics = {}
        try:
            metrics = json.loads(r.get("params_json") or "{}").get("metrics", {})
        except Exception:
            pass
        out.append({
            "version": r.get("version"),
            "model_name": r.get("model_name"),
            "train_end": str(r.get("train_end") or ""),
            "test_end": str(r.get("test_end") or ""),
            "feature_count": r.get("feature_count"),
            "status": r.get("status"),
            "is_active": bool(r.get("is_active")),
            "train_date": str(r.get("train_date") or ""),
            "model_path": r.get("model_path"),
            "metrics": metrics,
        })
    return out


if __name__ == "__main__":
    register_pit2_deploy()
