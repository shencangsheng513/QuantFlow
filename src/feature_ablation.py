r"""日历特征族消融对照实验（一次性脚本，可重复跑）。

回答一个具体问题：XGBoost/树模型的头号特征是 month / quarter / is_month_start
这类日历特征，它们是真信号还是时间伪相关？

方法：同一份数据、同一组超参，训练两遍——
  基线   全部 ~60 个特征
  消融   移除日历特征族（day_of_week / month / is_month_start / is_month_end / quarter）
对比测试集 AUC / accuracy，结果写入 feature_ablations 表。

只训 4 个轻量模型（LR / DT / RF / XGB），不碰 LSTM/Transformer：
消融验证的是"特征依赖"，树模型足以给出结论，且总时长控制在几分钟。

判读标准（与 feature_registry.record_ablation 一致）：
  去掉后 AUC 上升 > 0.005  → 日历特征是拖累（伪信号实锤，应移除）
  变化 |Δ| <= 0.005        → 冗余（可移除，省一族特征）
  去掉后 AUC 下降 > 0.005  → 有真实贡献（保留，且值得深挖）
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime

from config import MYSQL_CONFIG
from src.data_fetcher import load_from_database
from src.feature_engine import prepare_dataset, get_time_splits
from src.feature_registry import CALENDAR_FEATURES, record_ablation

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
import numpy as np


def _make_models(y_train):
    """与 model_trainer.train_all_models 保持同一组超参（公平对照）。"""
    from xgboost import XGBClassifier
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, C=0.1, random_state=42, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, min_samples_split=20, min_samples_leaf=10,
            random_state=42, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=20,
            min_samples_leaf=10, random_state=42, n_jobs=-1, class_weight="balanced"),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=len(y_train[y_train == 0]) / max(len(y_train[y_train == 1]), 1)),
    }


def _train_eval(train_df, val_df, test_df, feature_cols):
    """返回 {model_type: (auc, acc)}，只用测试集评估（与历史版本口径一致）。"""
    out = {}
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["target"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    for name, model in _make_models(y_train).items():
        model.fit(X_train_s, y_train)
        prob = model.predict_proba(X_test_s)[:, 1]
        pred = model.predict(X_test_s)
        auc = round(float(roc_auc_score(y_test, prob)), 4) if len(np.unique(y_test)) > 1 else 0.5
        acc = round(float(accuracy_score(y_test, pred)), 4)
        out[name] = (auc, acc)
    return out


def run_ablation():
    print("=" * 70)
    print("  日历特征族消融对照实验")
    print(f"  移除集合: {sorted(CALENDAR_FEATURES)}")
    print("=" * 70)

    print("\n[1/4] 加载数据...")
    df = load_from_database()
    print(f"  {len(df)} 行, {df['stock_code'].nunique()} 只")

    print("\n[2/4] 特征工程...")
    combined, feature_cols = prepare_dataset(df)
    ablated_cols = [c for c in feature_cols if c not in CALENDAR_FEATURES]
    print(f"  全特征 {len(feature_cols)} 个 → 消融后 {len(ablated_cols)} 个")

    print("\n[3/4] 时间切分...")
    train_df, val_df, test_df = get_time_splits(combined)
    print(f"  train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    print("\n[4/4] 训练对照（基线 → 消融）...")
    base = _train_eval(train_df, val_df, test_df, feature_cols)
    print("  基线完成:", {k: v[0] for k, v in base.items()})
    ablated = _train_eval(train_df, val_df, test_df, ablated_cols)
    print("  消融完成:", {k: v[0] for k, v in ablated.items()})

    experiment_id = f"abl_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    removed_set = ",".join(sorted(CALENDAR_FEATURES))

    print("\n" + "=" * 70)
    print(f"  实验结果（测试集）  实验ID: {experiment_id}")
    print("=" * 70)
    print(f"  {'模型':<22}{'AUC(基线)':>10}{'AUC(去日历)':>12}{'ΔAUC':>9}{'结论':>12}")
    summary = []
    for name in base:
        auc_w, acc_w = base[name]
        auc_o, acc_o = ablated[name]
        diff, verdict = record_ablation(
            experiment_id, removed_set, name, auc_w, auc_o, acc_w, acc_o)
        summary.append((name, auc_w, auc_o, diff, verdict))
        print(f"  {name:<22}{auc_w:>10.4f}{auc_o:>12.4f}{diff:>+9.4f}{verdict:>12}")
        print(f"  {'':<22}acc {acc_w:.4f} → {acc_o:.4f}")

    n_drag = sum(1 for s in summary if s[4] == "拖累(伪信号)")
    n_contrib = sum(1 for s in summary if s[4] == "有贡献")
    print("\n  总结论:", end=" ")
    if n_contrib > n_drag:
        print("日历特征族整体有真实贡献，保留（但需在报告里披露依赖）。")
    elif n_drag > n_contrib:
        print("日历特征族是拖累/冗余，建议从默认特征集中移除并重训。")
    else:
        print("证据混合：各模型结论不一致，建议逐模型决定，不宜一刀切。")
    print(f"  结果已入库 feature_ablations (experiment_id={experiment_id})")
    return summary


if __name__ == "__main__":
    run_ablation()
