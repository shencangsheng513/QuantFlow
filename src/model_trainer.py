"""模型训练模块 - 多模型对比 + 评估指标"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)
from sklearn.inspection import permutation_importance
from config import MODELS, MODELS as MODEL_CONFIG

# LSTM 支持
try:
    from src.lstm_model import train_lstm, StockLSTM
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False

# Transformer 支持
try:
    from src.transformer_model import train_transformer
    TRANSFORMER_AVAILABLE = True
except ImportError:
    TRANSFORMER_AVAILABLE = False


def train_all_models(train_df, val_df, test_df, feature_cols):
    """
    训练所有模型，返回对比结果

    返回: {
        "results": {model_name: metrics},
        "best_model": name,
        "trained_models": {name: model_object}
    }
    """
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["target"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["target"].values

    print(f"  训练集: {len(X_train)} 样本 (正例: {y_train.sum()}, 负例: {len(y_train)-y_train.sum()})")
    print(f"  验证集: {len(X_val)} 样本 (正例: {y_val.sum()}, 负例: {len(y_val)-y_val.sum()})")
    print(f"  测试集: {len(X_test)} 样本 (正例: {y_test.sum()}, 负例: {len(y_test)-y_test.sum()})")

    # 标准化
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, C=0.1, random_state=42, class_weight="balanced"
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, min_samples_split=20, min_samples_leaf=10,
            random_state=42, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=20,
            min_samples_leaf=10, random_state=42, n_jobs=-1,
            class_weight="balanced", oob_score=True  # OOB评分：自带验证集
        ),
        "xgboost": None,  # 单独处理
    }

    # 检查 xgboost 是否可用
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1)
        )
    except ImportError:
        print("  [WARN] XGBoost 未安装，跳过")
        models.pop("xgboost")

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"\n  训练 {MODEL_CONFIG[name]['name']}...")

        if name == "xgboost":
            # XGBoost 需要不同的接口
            model.fit(X_train_s, y_train)
            val_pred = model.predict(X_val_s)
            val_prob = model.predict_proba(X_val_s)[:, 1]
            test_pred = model.predict(X_test_s)
            test_prob = model.predict_proba(X_test_s)[:, 1]
        else:
            # scikit-learn 模型
            model.fit(X_train_s, y_train)
            val_pred = model.predict(X_val_s)
            val_prob = model.predict_proba(X_val_s)[:, 1]
            test_pred = model.predict(X_test_s)
            test_prob = model.predict_proba(X_test_s)[:, 1]

        # 验证集指标
        val_metrics = compute_metrics(y_val, val_pred, val_prob)

        # 测试集指标
        test_metrics = compute_metrics(y_test, test_pred, test_prob)

        # 计算置换重要性（比特征重要性更可靠）
        perm_imp = []
        try:
            n_jobs_perm = 1 if (name == "xgboost" or sys.platform == "win32") else -1
            perm_result = permutation_importance(
                model, X_test_s, y_test, n_repeats=10, random_state=42, n_jobs=n_jobs_perm
            )
            perm_imp = sorted(
                zip(feature_cols, perm_result.importances_mean.tolist()),
                key=lambda x: -x[1]
            )[:15]
        except Exception as e:
            # 特征重要性算不出来要可见，否则"模型可解释性"静默缺失
            print(f"[train] 排列重要性计算失败: {type(e).__name__}: {e}")

        # OOB评分（仅Random Forest）
        oob_score = None
        if hasattr(model, 'oob_score_'):
            oob_score = round(model.oob_score_, 4)

        results[name] = {
            "name": MODEL_CONFIG[name]["name"],
            "val": val_metrics,
            "test": test_metrics,
            "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
            "feature_importance": get_feature_importance(model, feature_cols, name),
            "permutation_importance": perm_imp,
            "oob_score": oob_score,
        }
        trained_models[name] = model

        print(f"    验证集: Acc={val_metrics['accuracy']:.3f} AUC={val_metrics['auc']:.3f}")
        print(f"    测试集: Acc={test_metrics['accuracy']:.3f} AUC={test_metrics['auc']:.3f}")

    # 训练 LSTM（如果可用）
    lstm_result = None
    if LSTM_AVAILABLE:
        print("\n  训练 LSTM 时序模型...")
        try:
            lstm_result = train_lstm(train_df, val_df, test_df, feature_cols)
            if lstm_result:
                results["lstm"] = {
                    "name": "LSTM 时序",
                    "val": lstm_result["val"],
                    "test": lstm_result["test"],
                    "confusion_matrix": [],
                    "feature_importance": [],
                }
                trained_models["lstm"] = lstm_result["model"]
                print(f"    验证集: Acc={lstm_result['val']['accuracy']:.3f} AUC={lstm_result['val']['auc']:.3f}")
                print(f"    测试集: Acc={lstm_result['test']['accuracy']:.3f} AUC={lstm_result['test']['auc']:.3f}")
        except Exception as e:
            print(f"    [WARN] LSTM 训练失败: {e}")

    # 训练 Transformer（如果可用）
    transformer_result = None
    if TRANSFORMER_AVAILABLE:
        print("\n  训练 Transformer 时序模型...")
        try:
            transformer_result = train_transformer(train_df, val_df, test_df, feature_cols)
            if transformer_result:
                results["transformer"] = {
                    "name": "Transformer 时序",
                    "val": transformer_result["val"],
                    "test": transformer_result["test"],
                    "confusion_matrix": [],
                    "feature_importance": [],
                }
                trained_models["transformer"] = transformer_result["model"]
                print(f"    验证集: Acc={transformer_result['val']['accuracy']:.3f} AUC={transformer_result['val']['auc']:.3f}")
                print(f"    测试集: Acc={transformer_result['test']['accuracy']:.3f} AUC={transformer_result['test']['auc']:.3f}")
        except Exception as e:
            print(f"    [WARN] Transformer 训练失败: {e}")

    # 找最优模型（按测试集 AUC 排序）
    best_name = max(results.keys(), key=lambda k: results[k]["test"]["auc"])

    return {
        "results": results,
        "best_model": best_name,
        "best_auc": results[best_name]["test"]["auc"],
        "trained_models": trained_models,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "lstm_result": lstm_result,
    }


def compute_metrics(y_true, y_pred, y_prob):
    """计算完整评估指标"""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auc": round(roc_auc_score(y_true, y_prob), 4) if len(np.unique(y_true)) > 1 else 0.5,
    }


def get_feature_importance(model, feature_cols, name):
    """获取特征重要性"""
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_[0])
    else:
        return []

    importance = sorted(zip(feature_cols, imp.tolist()), key=lambda x: -x[1])
    return importance[:15]  # Top 15


def auto_tune(X_train, y_train, model_name="random_forest"):
    """自动调参 - 用GridSearchCV/RandomizedSearchCV找最优参数"""
    print(f"\n  [调参] 对 {model_name} 进行自动调参...")

    param_grids = {
        "random_forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [6, 8, 10, None],
            "min_samples_split": [10, 20, 30],
            "min_samples_leaf": [5, 10, 15],
        },
        "xgboost": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9],
        },
        "decision_tree": {
            "max_depth": [4, 6, 8, 10],
            "min_samples_split": [10, 20, 30],
            "min_samples_leaf": [5, 10, 15],
        },
    }

    if model_name not in param_grids:
        print(f"    [WARN] {model_name} 不支持自动调参")
        return None

    # 用时间序列分割避免数据泄露
    tscv = TimeSeriesSplit(n_splits=3)

    if model_name == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(
            random_state=42, use_label_encoder=False,
            eval_metric="logloss"
        )
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            random_state=42, n_jobs=-1, class_weight="balanced"
        )
    else:
        model = DecisionTreeClassifier(
            random_state=42, class_weight="balanced"
        )

    # 参数太多用RandomizedSearch，少用GridSearch
    n_combos = 1
    for v in param_grids[model_name].values():
        n_combos *= len(v)

    if n_combos > 20:
        search = RandomizedSearchCV(
            model, param_grids[model_name],
            n_iter=min(20, n_combos),
            cv=tscv, scoring='roc_auc',
            random_state=42, n_jobs=-1
        )
    else:
        search = GridSearchCV(
            model, param_grids[model_name],
            cv=tscv, scoring='roc_auc', n_jobs=-1
        )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    search.fit(X_train_s, y_train)

    print(f"    最优AUC: {search.best_score_:.4f}")
    print(f"    最优参数: {search.best_params_}")

    return {
        "best_model": search.best_estimator_,
        "best_params": search.best_params_,
        "best_score": round(search.best_score_, 4),
        "scaler": scaler,
    }


def cross_validate(X, y, model_class, model_params, n_splits=5):
    """时间序列交叉验证"""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = {"accuracy": [], "auc": [], "f1": []}

    scaler = StandardScaler()

    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        model = model_class(**model_params)
        model.fit(X_train_s, y_train)

        pred = model.predict(X_val_s)
        prob = model.predict_proba(X_val_s)[:, 1]

        scores["accuracy"].append(accuracy_score(y_val, pred))
        scores["f1"].append(f1_score(y_val, pred, zero_division=0))
        if len(np.unique(y_val)) > 1:
            scores["auc"].append(roc_auc_score(y_val, prob))

    return {k: round(np.mean(v), 4) for k, v in scores.items()}


if __name__ == "__main__":
    print("模型训练模块加载成功")
    print(f"可用模型: {list(MODELS.keys())}")
