"""模型版本管理模块 - 记录每次训练的算法、日期、指标"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import json
import pymysql
from datetime import datetime
from config import MYSQL_CONFIG, MODELS_DIR


def init_model_table():
    """创建模型管理表 + 审批日志表 + status 列迁移（幂等，可重复调用）"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_versions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            version VARCHAR(50) NOT NULL,
            model_type VARCHAR(50) NOT NULL,
            model_name VARCHAR(100),
            train_samples INT,
            val_samples INT,
            test_samples INT,
            feature_count INT,
            train_start DATE,
            train_end DATE,
            val_start DATE,
            val_end DATE,
            test_start DATE,
            test_end DATE,
            accuracy DECIMAL(6,4),
            precision_score DECIMAL(6,4),
            recall_score DECIMAL(6,4),
            f1_score DECIMAL(6,4),
            auc DECIMAL(6,4),
            val_accuracy DECIMAL(6,4),
            val_auc DECIMAL(6,4),
            train_date DATETIME,
            model_path VARCHAR(500),
            params_json TEXT,
            notes TEXT,
            is_active BOOLEAN DEFAULT TRUE,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 审批闸门迁移：status 列（pending=待审批 / approved=已批准 / rejected=已驳回）。
    # 已存在的旧行一律落为 pending——如实反映"从未经过审批"这一事实，不做静默豁免。
    cursor.execute("SHOW COLUMNS FROM model_versions LIKE 'status'")
    if cursor.fetchone() is None:
        cursor.execute("""
            ALTER TABLE model_versions
            ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'pending' AFTER notes
        """)

    # 审批日志表：谁在什么时候批准/驳回了哪个版本，为什么
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_approvals (
            id INT AUTO_INCREMENT PRIMARY KEY,
            version VARCHAR(50) NOT NULL,
            action VARCHAR(20) NOT NULL,
            reason TEXT,
            operator VARCHAR(100) DEFAULT 'local',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    cursor.close()
    conn.close()


def _version_taken(conn, version):
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM model_versions WHERE version = %s", (version,))
    taken = cursor.fetchone()[0] > 0
    cursor.close()
    return taken


def _free_version(model_dir, base):
    """取一个「库里没这一行、磁盘上也没同名 pkl」的版本号（撞了就 _2、_3 往后排）。

    为什么必须两个来源都查：只查库会覆盖库里没登记的孤儿文件；只查文件会在
    「删了文件重新训」时把历史行的版本号抢过来。
    **存量那些已经撞好的号一律不动**（改它等于销毁实验历史），这里只保证从现在起不再新增碰撞。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    try:
        cand, n = base, 1
        while _version_taken(conn, cand) or os.path.exists(
                os.path.join(model_dir, f"{cand}.pkl")):
            n += 1
            cand = f"{base}_{n}"
        return cand
    finally:
        conn.close()


def save_model_version(model_obj, scaler, feature_cols, results, train_df, val_df, test_df, notes=""):
    """
    保存模型版本到数据库和文件系统

    参数:
        model_obj: 训练好的模型对象
        scaler: StandardScaler 对象
        feature_cols: 特征列名列表
        results: 模型评估结果 dict
        train_df, val_df, test_df: 数据集（用于记录样本数和时间范围）
        notes: 备注
    """
    init_model_table()

    # 保存模型文件
    model_dir = MODELS_DIR
    os.makedirs(model_dir, exist_ok=True)
    # 版本号只到秒，而流水线 Phase 6 连着调 6 次本函数（最优 + 5 个备选），全落在同一秒：
    # 旧写法于是给出同一个 version → models/<version>.pkl 被写 6 遍、后一次覆盖前一次，
    # 表里 5 行的「模型文件」装的是别人的权重，approve_model 再按 version UPDATE 就一次上线 6 个。
    # 现网实测（REQ-20260925-069 §1）：v20260905_114026 一行号 6 行记录 1 个文件。
    version = _free_version(model_dir, f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    model_path = os.path.join(model_dir, f"{version}.pkl")

    with open(model_path, "wb") as f:
        pickle.dump({
            "model": model_obj,
            "scaler": scaler,
            "features": feature_cols,
            "version": version,
            "saved_at": datetime.now().isoformat(),
        }, f)

    # 写入数据库。
    # 审批闸门：新训练版本一律 pending + 不激活，禁止流水线自动上线。
    # 只有 approve_model() 能把版本置为 approved + active。
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    test_metrics = results.get("test", {})
    val_metrics = results.get("val", {})

    cursor.execute("""
        INSERT INTO model_versions (
            version, model_type, model_name, train_samples, val_samples, test_samples,
            feature_count, train_start, train_end, val_start, val_end, test_start, test_end,
            accuracy, precision_score, recall_score, f1_score, auc,
            val_accuracy, val_auc, train_date, model_path, params_json, notes,
            status, is_active
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', FALSE)
    """, (
        version,
        results.get("model_type", "unknown"),
        results.get("name", "unknown"),
        len(train_df), len(val_df), len(test_df),
        len(feature_cols),
        str(train_df["trade_date"].min()) if len(train_df) > 0 else None,
        str(train_df["trade_date"].max()) if len(train_df) > 0 else None,
        str(val_df["trade_date"].min()) if len(val_df) > 0 else None,
        str(val_df["trade_date"].max()) if len(val_df) > 0 else None,
        str(test_df["trade_date"].min()) if len(test_df) > 0 else None,
        str(test_df["trade_date"].max()) if len(test_df) > 0 else None,
        test_metrics.get("accuracy", 0),
        test_metrics.get("precision", 0),
        test_metrics.get("recall", 0),
        test_metrics.get("f1", 0),
        test_metrics.get("auc", 0),
        val_metrics.get("accuracy", 0),
        val_metrics.get("auc", 0),
        datetime.now(),
        model_path,
        json.dumps(results.get("params", {}), ensure_ascii=False),
        notes,
    ))

    conn.commit()
    cursor.close()
    conn.close()

    print(f"  模型版本 {version} 已保存")
    return version


def get_model_history(limit=20):
    """获取模型版本历史（含审批状态）"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)

    cursor.execute("""
        SELECT id, version, model_type, model_name, train_samples, val_samples, test_samples,
               feature_count, accuracy, precision_score, recall_score, f1_score, auc,
               val_accuracy, val_auc, train_date, model_path, notes, status, created_at
        FROM model_versions
        ORDER BY created_at DESC
        LIMIT %s
    """, (limit,))

    history = cursor.fetchall()
    cursor.close()
    conn.close()

    return history


def get_active_model():
    """获取当前激活的模型。

    审批闸门：只认 status='approved' 且 is_active=TRUE 的版本。
    流水线新产出的 pending 版本绝不会从这里漏出去。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)

    cursor.execute("""
        SELECT * FROM model_versions
        WHERE status = 'approved' AND is_active = TRUE
        ORDER BY created_at DESC, id DESC
        LIMIT 1
    """)
    # 二次排序是必需的：created_at 是秒精度 DATETIME，撞号那 4~6 行完全同刻，
    # 只按 created_at 排 = 平手任取（同一份库两次调用可以给出不同模型）。

    model_info = cursor.fetchone()
    cursor.close()
    conn.close()

    if model_info and model_info["model_path"] and os.path.exists(model_info["model_path"]):
        with open(model_info["model_path"], "rb") as f:
            model_data = pickle.load(f)
        return model_data, model_info

    return None, None


def active_model_state():
    """"此刻线上到底是哪个模型"的四态判定（只读），给 /api/active 用。

    `get_active_model()` 只回 `(model_data, model_info)` 或 `(None, None)`——
    「31 行全是 pending 没人批准过」「批了但没激活」「active 行的 pkl 文件不在了」
    「文件在但读不出来」四种完全不同的真相，在界面上是同一个 404。
    本函数把它们分开命名，并把每一态的**分母**一起带出去。
    连接失败**不在这里吞**：那要报成"查不了"，不是"没有"。

    返回 (state, info, model_data)；state ∈
      no_rows / none_approved / approved_not_active / active_file_missing
      / active_unreadable / active
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    try:
        cursor.execute("SELECT COUNT(*) n FROM model_versions")
        total = cursor.fetchone()["n"]
        if total == 0:
            return "no_rows", None, None

        cursor.execute("SELECT COUNT(*) n FROM model_versions WHERE status = 'approved'")
        approved = cursor.fetchone()["n"]
        if approved == 0:
            return "none_approved", {"total_rows": total, "approved": 0}, None

        cursor.execute("SELECT COUNT(*) n FROM model_versions "
                       "WHERE status = 'approved' AND is_active = TRUE")
        active_n = cursor.fetchone()["n"]
        if active_n == 0:
            return ("approved_not_active",
                    {"total_rows": total, "approved": approved, "active_rows": 0}, None)

        cursor.execute("""
            SELECT * FROM model_versions
            WHERE status = 'approved' AND is_active = TRUE
            ORDER BY created_at DESC, id DESC LIMIT 1
        """)
        row = cursor.fetchone()
        info = dict(row)
        info.update(total_rows=total, approved=approved, active_rows=active_n)
        cursor.execute("SELECT COUNT(*) n FROM model_versions WHERE version = %s",
                       (row["version"],))
        info["version_rows"] = cursor.fetchone()["n"]

        path = row["model_path"]
        if not path or not os.path.exists(path):
            return "active_file_missing", info, None
        try:
            with open(path, "rb") as f:
                model_data = pickle.load(f)
        except Exception as e:
            info["load_error"] = f"{type(e).__name__}: {e}"
            return "active_unreadable", info, None
        return "active", info, model_data
    finally:
        cursor.close()
        conn.close()


def version_row_counts():
    """每个版本号对应几行记录（只读）。

    撞号是旧版 `save_model_version` 留下的存量（现网 4 个号对应 4~6 行，本轮刻意不回填——
    改它等于销毁实验历史）。读接口必须把「这个号不代表一个模型」标出来，
    否则界面会把 6 行印成 6 个可分别批准的模型，而按号批准会一次上线 6 个。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT version, COUNT(*) n FROM model_versions "
                       "GROUP BY version")
        return {v: n for v, n in cursor.fetchall()}
    finally:
        cursor.close()
        conn.close()


def deactivate_all_models():
    """停用所有未批准模型的激活状态。

    审批闸门语义：已批准（approved）的线上模型不受流水线重跑影响——
    新版本没批下来之前，线上继续用旧的。pending 版本本来就不该 active，这里兜底清理。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("UPDATE model_versions SET is_active = FALSE WHERE status != 'approved'")
    conn.commit()
    cursor.close()
    conn.close()


def _log_approval(cursor, version, action, reason, operator):
    cursor.execute("""
        INSERT INTO model_approvals (version, action, reason, operator)
        VALUES (%s, %s, %s, %s)
    """, (version, action, reason, operator))


def _resolve_target(cursor, version, row_id=None):
    """把"要处理哪一条模型记录"唯一定位到一行；定位不了就抛错，**绝不猜一个动手**。

    为什么要这一层：版本号只到秒，流水线同一次跑会产出 4~6 行同一个 version（现网
    `v20260905_114026` 就是 6 行：决策树/逻辑回归/随机森林/XGBoost/LSTM/Transformer），
    而旧写法 `UPDATE model_versions ... WHERE version=%s` 一次改 6 行——
    点"批准决策树"会把另外 5 个从没被评估过的权重一起置成 active。
    审批是要改生产状态的动作，歧义在这里必须是失败，不是"取第一个"。
    """
    if row_id is not None:
        cursor.execute("SELECT id, version, model_name, status FROM model_versions WHERE id = %s",
                       (row_id,))
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"库里没有 id={row_id} 这条模型记录")
        return row

    cursor.execute("SELECT id, version, model_name, status FROM model_versions "
                   "WHERE version = %s ORDER BY id", (version,))
    rows = cursor.fetchall()
    if not rows:
        raise ValueError(f"版本 {version} 不存在")
    if len(rows) > 1:
        listing = "、".join(f"#{r['id']}={r['model_name']}" for r in rows)
        raise ValueError(f"版本号 {version} 对应 {len(rows)} 行（{listing}），"
                         f"分不清要处理哪一个——请按 id 逐条操作")
    return rows[0]


def approve_model(version, operator="local", notes="", row_id=None):
    """批准**一条**记录并激活上线（单一动作：批准即上线，避免两步状态不一致）。

    同族处理：其余已批准版本保留 approved 身份但下线，可随时再激活。
    `version` 撞上多行时（存量 4 个版本号就是这样）必须改传 `row_id`，本函数会抛错点名。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)

    target = _resolve_target(cursor, version, row_id)
    if target["status"] == "rejected":
        cursor.close(); conn.close()
        raise ValueError(f"#{target['id']}（{target['model_name']}）已被驳回，不能批准")

    cursor.execute("UPDATE model_versions SET is_active = FALSE WHERE status = 'approved'")
    cursor.execute("""
        UPDATE model_versions SET status = 'approved', is_active = TRUE
        WHERE id = %s
    """, (target["id"],))
    _log_approval(cursor, target["version"], "approve",
                  f"{notes} [id={target['id']} {target['model_name']}]", operator)

    conn.commit()
    cursor.close()
    conn.close()
    print(f"  模型 #{target['id']}（{target['model_name']}，版本 {target['version']}）已批准并上线")
    return target["id"]


def reject_model(version, reason="", operator="local", row_id=None):
    """驳回**一条**记录：status 置 rejected，永不可激活（除非人工改库，日志里有记录）。

    与 approve_model 对称：旧写法按 version UPDATE，在撞号版本上驳回一个是驳回 4~6 个。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)

    target = _resolve_target(cursor, version, row_id)
    cursor.execute("""
        UPDATE model_versions SET status = 'rejected', is_active = FALSE
        WHERE id = %s
    """, (target["id"],))
    _log_approval(cursor, target["version"], "reject",
                  f"{reason} [id={target['id']} {target['model_name']}]", operator)

    conn.commit()
    cursor.close()
    conn.close()
    print(f"  模型 #{target['id']}（{target['model_name']}，版本 {target['version']}）已驳回")
    return target["id"]


def get_pending_models(limit=20):
    """获取所有待审批版本（最新在前）"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)

    cursor.execute("""
        SELECT id, version, model_type, model_name, feature_count,
               accuracy, precision_score, recall_score, f1_score, auc,
               val_accuracy, val_auc, train_samples, test_samples,
               train_date, notes, created_at
        FROM model_versions
        WHERE status = 'pending'
        ORDER BY created_at DESC
        LIMIT %s
    """, (limit,))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows


def get_approval_log(limit=50):
    """获取审批操作记录（审计用）"""
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(pymysql.cursors.DictCursor)

    cursor.execute("""
        SELECT id, version, action, reason, operator, created_at
        FROM model_approvals
        ORDER BY created_at DESC
        LIMIT %s
    """, (limit,))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows


def activate_model(version):
    """激活指定版本的模型。

    审批闸门：只有 approved 版本允许激活。pending 版本须先走 approve_model()。
    """
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    cursor.execute("SELECT status FROM model_versions WHERE version = %s", (version,))
    row = cursor.fetchone()
    if row is None:
        cursor.close(); conn.close()
        raise ValueError(f"版本 {version} 不存在")
    if row[0] != "approved":
        cursor.close(); conn.close()
        raise ValueError(f"版本 {version} 状态为 {row[0]}，未批准的版本不能激活，请先走审批（approve_model）")
    deactivate_all_models()
    cursor.execute("""
        UPDATE model_versions SET is_active = TRUE
        WHERE version = %s AND status = 'approved'
    """, (version,))
    conn.commit()
    cursor.close()
    conn.close()


if __name__ == "__main__":
    init_model_table()
    print("模型版本管理表已初始化")
