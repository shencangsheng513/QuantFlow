r"""特征贡献度入库：让"模型靠什么在预测"有据可查。

对应平台建议四（特征管理中心）的轻量落地：
- 不做上百特征的登记系统（当前 60 个特征，痛点不存在，避免过度设计）；
- 只做两件事：① 每次训练的特征重要性入库（此前只散落在 pipeline_log.json）；
  ② 特征消融实验结果入库（回答"去掉某族特征，模型变好还是变差"）。

规约：
- 只建新表，不改 model_versions 结构。
- record 系列幂等（同版本重跑用 REPLACE 语义，先删后插）。
- 全部由流水线/实验脚本显式调用，web 层只读。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pymysql
from config import MYSQL_CONFIG

# 日历特征族：消融实验的对象。这族特征在同一天对所有股票取值相同，
# 模型若依赖它们，学到的是"某段时间整体涨跌"的时间伪相关，不是个股信号。
CALENDAR_FEATURES = {"day_of_week", "month", "is_month_start", "is_month_end", "quarter"}


def init_feature_tables():
    """建 feature_importance 与 feature_ablations 表（幂等）"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS feature_importance (
            id INT AUTO_INCREMENT PRIMARY KEY,
            version VARCHAR(50) NOT NULL,
            model_type VARCHAR(50) NOT NULL,
            feature_name VARCHAR(100) NOT NULL,
            importance DECIMAL(12,8) NOT NULL,
            is_calendar BOOLEAN NOT NULL DEFAULT FALSE,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE KEY uq_vmf (version, model_type, feature_name)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS feature_ablations (
            id INT AUTO_INCREMENT PRIMARY KEY,
            experiment_id VARCHAR(60) NOT NULL,
            removed_set VARCHAR(200) NOT NULL,
            model_type VARCHAR(50) NOT NULL,
            auc_with DECIMAL(6,4),
            auc_without DECIMAL(6,4),
            acc_with DECIMAL(6,4),
            acc_without DECIMAL(6,4),
            diff_auc DECIMAL(6,4),
            verdict VARCHAR(20),
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    cur.close()
    conn.close()


def record_feature_importance(version, results):
    """把 train_all_models 的 results 中各模型 feature_importance 写入。

    参数 results: daily_pipeline 里 results["results"]，每个元素含
                  feature_importance: [(feature, importance), ...]
    幂等：同 (version, model_type) 重跑先删后插。
    返回写入行数。
    """
    init_feature_tables()
    rows = []
    for model_type, r in (results or {}).items():
        for feat, imp in (r.get("feature_importance") or []):
            rows.append((version, model_type, feat, float(imp), feat in CALENDAR_FEATURES))
    if not rows:
        return 0

    conn = pymysql.connect(**MYSQL_CONFIG)
    cur = conn.cursor()
    model_types = {r[1] for r in rows}
    for mt in model_types:
        cur.execute("""
            DELETE FROM feature_importance WHERE version = %s AND model_type = %s
        """, (version, mt))
    cur.executemany("""
        INSERT INTO feature_importance
            (version, model_type, feature_name, importance, is_calendar)
        VALUES (%s, %s, %s, %s, %s)
    """, rows)
    conn.commit()
    n = cur.rowcount
    cur.close()
    conn.close()
    print(f"  特征重要性已入库: {version} 共 {n} 条")
    return n


def record_ablation(experiment_id, removed_set, model_type, auc_with, auc_without,
                    acc_with, acc_without):
    """记录一次消融对照结果，并给出结论判定。

    diff_auc = auc_without - auc_with：
      > 0    去掉后更好 → 这族特征是拖累（伪信号实锤）
      ≈ 0    无影响     → 冗余特征
      < 0    去掉后变差 → 这族特征有真实贡献
    """
    diff = round(float(auc_without) - float(auc_with), 4)
    if diff > 0.005:
        verdict = "拖累(伪信号)"
    elif diff > -0.005:
        verdict = "无影响(冗余)"
    else:
        verdict = "有贡献"

    init_feature_tables()
    conn = pymysql.connect(**MYSQL_CONFIG)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO feature_ablations
            (experiment_id, removed_set, model_type, auc_with, auc_without,
             acc_with, acc_without, diff_auc, verdict)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (experiment_id, removed_set, model_type, auc_with, auc_without,
          acc_with, acc_without, diff, verdict))
    conn.commit()
    cur.close()
    conn.close()
    return diff, verdict


def get_top_features(limit=20):
    """跨版本聚合：每个特征的平均贡献度（按 xgboost+random_forest 合计排序）"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cur = conn.cursor(pymysql.cursors.DictCursor)
    cur.execute("""
        SELECT feature_name,
               ANY_VALUE(is_calendar) AS is_calendar,
               COUNT(DISTINCT version) AS versions,
               ROUND(AVG(importance), 6) AS avg_importance,
               ROUND(MAX(importance), 6) AS max_importance
        FROM feature_importance
        GROUP BY feature_name
        ORDER BY avg_importance DESC
        LIMIT %s
    """, (limit,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def get_ablation_history(limit=20):
    conn = pymysql.connect(**MYSQL_CONFIG)
    cur = conn.cursor(pymysql.cursors.DictCursor)
    cur.execute("""
        SELECT experiment_id, removed_set, model_type, auc_with, auc_without,
               acc_with, acc_without, diff_auc, verdict, created_at
        FROM feature_ablations
        ORDER BY created_at DESC
        LIMIT %s
    """, (limit,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


if __name__ == "__main__":
    init_feature_tables()
    print("特征表初始化完成")
    top = get_top_features(10)
    if top:
        print("当前跨版本 Top 特征:")
        for r in top:
            tag = " [日历]" if r["is_calendar"] else ""
            print(f"  {r['feature_name']}{tag}: avg={r['avg_importance']}")
    else:
        print("暂无数据（跑一次流水线或消融实验后写入）")
