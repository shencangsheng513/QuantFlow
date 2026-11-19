"""每日流水线 - 完整的 ML 量化学习循环"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Windows Python 3.8+ DLL search fix for PyTorch c10.dll / torch_cpu.dll
_DLL_HANDLE = None
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _torch_lib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(_torch_lib):
        try:
            _DLL_HANDLE = os.add_dll_directory(_torch_lib)
            import torch  # preload torch DLLs into process
        except Exception:
            pass

import pandas as pd
import numpy as np
import json
import pickle
from datetime import datetime, timedelta

from config import MYSQL_CONFIG, TARGET_DAYS, LOGS_DIR
from src.data_fetcher import (fetch_all_stocks, save_to_database,
                               load_from_database)
from src.feature_engine import prepare_dataset, get_time_splits
from src.model_trainer import train_all_models
from src.backtest import BacktestEngine
from src.model_manager import (save_model_version, get_model_history, get_active_model,
                                init_model_table, deactivate_all_models)
from src.feature_registry import record_feature_importance
from src.pipeline_tracker import PipelineTracker
from src.risk_flags import build_risk_snapshot, build_risk_list


def run_full_pipeline(skip_fetch=False):
    """运行完整的每日流水线（含执行记录；任何异常都会留痕后原样抛出）

    skip_fetch=True 时跳过 Phase 1（数据已是最新时省 1-2 分钟抓取时间）。
    """
    tracker = PipelineTracker()
    try:
        return _pipeline_body(tracker, skip_fetch=skip_fetch)
    except Exception:
        tracker.fail_running()
        raise


def _pipeline_body(tracker, skip_fetch=False):
    print("=" * 70)
    print(f"  量化 ML 平台 - 每日流水线  [{tracker.run_id}]")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ===== Phase 1: 数据抓取 =====
    if skip_fetch:
        print("\n[Phase 1] 数据抓取：跳过（--skip-fetch）")
    else:
        tracker.begin("1.数据抓取")
        _t0 = datetime.now()
        print("\n[Phase 1] 数据抓取...")
        try:
            df_stocks = fetch_all_stocks()
            if len(df_stocks) > 0:
                n = save_to_database(df_stocks)
                print(f"  股票数据: {len(df_stocks)} 条入库")
            else:
                print("  股票数据抓取失败，使用数据库已有数据")
        except Exception as e:
            print(f"  [WARN] 股票数据抓取异常: {e}")
        tracker.end("1.数据抓取", (datetime.now() - _t0).total_seconds())

    # ===== Phase 2: 加载和清洗数据 =====
    tracker.begin("2.加载数据")
    _t0 = datetime.now()
    print("\n[Phase 2] 加载数据...")
    df = load_from_database()
    print(f"  数据库中共 {len(df)} 条记录, {df['stock_code'].nunique()} 只股票")
    print(f"  时间范围: {df['trade_date'].min()} ~ {df['trade_date'].max()}")
    tracker.set_detail("2.加载数据", f"{len(df)} 行 / {df['stock_code'].nunique()} 只")
    tracker.end("2.加载数据", (datetime.now() - _t0).total_seconds())

    # ===== Phase 3: 特征工程 =====
    tracker.begin("3.特征工程")
    _t0 = datetime.now()
    print("\n[Phase 3] 特征工程...")
    combined, feature_cols = prepare_dataset(df)
    if combined is None:
        err = RuntimeError("特征工程失败：prepare_dataset 返回空")
        tracker.fail("3.特征工程", err)
        raise err
    print(f"  生成 {len(feature_cols)} 个特征")
    print(f"  有效样本: {len(combined)} 条")
    print(f"  特征: {feature_cols[:10]}...")
    tracker.set_detail("3.特征工程", f"{len(feature_cols)} 特征 / {len(combined)} 样本")
    tracker.end("3.特征工程", (datetime.now() - _t0).total_seconds())

    # ===== Phase 4: 时间切分 =====
    tracker.begin("4.时间切分")
    _t0 = datetime.now()
    print("\n[Phase 4] 时间切分...")
    train_df, val_df, test_df = get_time_splits(combined)
    print(f"  训练集 (2021-2023): {len(train_df)} 条")
    print(f"  验证集 (2024): {len(val_df)} 条")
    print(f"  测试集 (2025): {len(test_df)} 条")

    if len(train_df) < 100 or len(test_df) < 50:
        err = RuntimeError(f"数据量不足: train={len(train_df)} test={len(test_df)}")
        tracker.fail("4.时间切分", err)
        raise err
    tracker.end("4.时间切分", (datetime.now() - _t0).total_seconds())

    # ===== Phase 5: 训练所有模型 =====
    tracker.begin("5.训练模型")
    _t0 = datetime.now()
    print("\n[Phase 5] 训练所有模型...")
    results = train_all_models(train_df, val_df, test_df, feature_cols)
    tracker.set_detail("5.训练模型",
                       f"最优: {results['best_model']} AUC={results['best_auc']}")
    tracker.end("5.训练模型", (datetime.now() - _t0).total_seconds())

    # ===== Phase 6: 保存模型版本 =====
    tracker.begin("6.保存版本")
    _t0 = datetime.now()
    print("\n[Phase 6] 保存模型版本...")
    init_model_table()
    deactivate_all_models()

    best_name = results["best_model"]
    best_model = results["trained_models"][best_name]
    best_result = results["results"][best_name]

    # 保存最优模型
    version = save_model_version(
        best_model, results["scaler"], feature_cols,
        {**best_result, "name": best_result["name"], "model_type": best_name},
        train_df, val_df, test_df,
        notes=f"每日流水线自动生成, 最优模型: {best_result['name']}"
    )

    # 也保存其他模型用于对比
    for name, model in results["trained_models"].items():
        if name != best_name:
            r = results["results"][name]
            save_model_version(
                model, results["scaler"], feature_cols,
                {**r, "name": r["name"], "model_type": name},
                train_df, val_df, test_df,
                notes=f"备选模型: {r['name']}"
            )
    tracker.set_detail("6.保存版本", f"新版本 {version}（pending，待审批）")
    tracker.end("6.保存版本", (datetime.now() - _t0).total_seconds())

    # ===== Phase 7: 生成预测 =====
    tracker.begin("7.生成预测")
    _t0 = datetime.now()
    print("\n[Phase 7] 生成最新预测...")
    # 风险旗标独立降级：算不出来只记 WARN，不挡预测/回测
    by_code = {}
    risk_summary = {"status": "ok"}
    risk_list = None   # None = 本轮没算出名单（旧日志/计算失败），[] = 算过且今天没有
    try:
        _t_risk = datetime.now()
        _snap = build_risk_snapshot(combined)
        by_code = _snap["by_code"]
        risk_summary = {k: v for k, v in _snap.items() if k != "by_code"}
        risk_list = build_risk_list(_snap)
        risk_summary["elapsed_ms"] = int((datetime.now() - _t_risk).total_seconds() * 1000)
        print(f"  风险旗标 (东财前复权): as_of={risk_summary['as_of']} "
              f"股票={risk_summary['n_stocks']} WVF首绿={risk_summary['n_wvf_onset']} "
              f"MACD柱翻绿={risk_summary['n_macd_hist_dn']} "
              f"同日={risk_summary['n_onset_and_hist_dn']} 名单={len(risk_list)} "
              f"({risk_summary['elapsed_ms']}ms，提示非买卖建议)")
    except Exception as e:
        risk_summary = {"status": "error", "error": str(e)}
        risk_list = None
        print(f"  [WARN] 风险旗标计算失败（不影响预测/训练）: {e}")

    latest_predictions = generate_latest_predictions(
        combined, best_model, results["scaler"], feature_cols
    )
    for p in latest_predictions:
        if p["stock_code"] in by_code:
            p["risk"] = by_code[p["stock_code"]]
    tracker.set_detail("7.生成预测", f"{len(latest_predictions)} 条预测")
    tracker.end("7.生成预测", (datetime.now() - _t0).total_seconds())

    # ===== Phase 8: 回测（手续费、滑点、仓位管理） =====
    tracker.begin("8.回测")
    _t0 = datetime.now()
    print("\n[Phase 8] 完整回测...")
    engine = BacktestEngine(
        initial_capital=1000000,  # 100万
        commission=0.001,         # 0.1% 手续费
        slippage=0.0005,          # 0.05% 滑点
        max_position_pct=0.2,     # 单只最多20%
        stop_loss=-0.05,          # 止损 -5%
        take_profit=0.10,         # 止盈 +10%
    )
    backtest_results = engine.run(test_df, best_model, results["scaler"], feature_cols)
    tracker.end("8.回测", (datetime.now() - _t0).total_seconds())

    # ===== Phase 9: 保存日志 =====
    tracker.begin("9.保存日志")
    _t0 = datetime.now()
    print("\n[Phase 9] 保存日志...")
    # 收集所有模型的特征重要性
    all_feature_importance = {}
    for name, r in results["results"].items():
        if r.get("feature_importance"):
            all_feature_importance[name] = [
                {"feature": f, "importance": round(imp, 6)}
                for f, imp in r["feature_importance"]
            ]

    log = {
        "time": datetime.now().isoformat(),
        "version": version,
        "best_model": best_result["name"],
        "best_auc": best_result["test"]["auc"],
        "all_results": {k: v["test"] for k, v in results["results"].items()},
        "feature_importance": all_feature_importance,
        "latest_predictions": latest_predictions[:10] if latest_predictions else [],
        "risk_summary": risk_summary,
        "risk_list": risk_list,
        "backtest": backtest_results,
    }

    # 特征重要性入库（feature_importance 表）：json 日志之外多一份可查询的持久记录
    try:
        record_feature_importance(version, results["results"])
    except Exception as e:
        print(f"  [WARN] 特征重要性入库失败（不影响流水线）: {e}")
    tracker.set_detail("9.保存日志", f"pipeline_log + feature_importance 已写入")
    tracker.end("9.保存日志", (datetime.now() - _t0).total_seconds())
    log_path = os.path.join(LOGS_DIR, "pipeline_log.json")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logs = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            logs = json.load(f)
    logs.append(log)
    logs = logs[-100:]
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)

    # ===== 总结 =====
    print("\n" + "=" * 70)
    print("  流水线完成！")
    print("=" * 70)
    print(f"  最优模型: {best_result['name']}")
    print(f"  版本: {version}")
    print(f"  测试集指标:")
    for k, v in best_result["test"].items():
        print(f"    {k}: {v}")
    print(f"  特征重要性 Top 5:")
    for feat, imp in best_result.get("feature_importance", [])[:5]:
        print(f"    {feat}: {imp:.4f}")

    # ===== Phase 10: 交叉熵评估 =====
    tracker.begin("10.交叉熵评估")
    _t0 = datetime.now()
    print("\n[Phase 10] 交叉熵评估...")
    ce_results = compute_cross_entropy(combined, best_model, results["scaler"], feature_cols)

    # 更新日志（加上交叉熵）
    log["cross_entropy"] = ce_results
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)
    tracker.set_detail("10.交叉熵评估", str(ce_results.get("cross_entropy", ce_results.get("status", ""))))
    tracker.end("10.交叉熵评估", (datetime.now() - _t0).total_seconds())

    print(f"\n  执行记录: run_id={tracker.run_id}（pipeline_runs 表可查）")
    return results


def generate_latest_predictions(df, model, scaler, feature_cols):
    """用最新数据生成预测"""
    # 取最近一天的数据
    latest = df.sort_values("trade_date").groupby("stock_code").tail(1)
    if len(latest) == 0:
        return []

    X = latest[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    X_s = scaler.transform(X)

    probs = model.predict_proba(X_s)[:, 1]
    preds = model.predict(X_s)

    predictions = []
    for i, (_, row) in enumerate(latest.iterrows()):
        predictions.append({
            "stock_code": row["stock_code"],
            "trade_date": str(row["trade_date"].date()) if hasattr(row["trade_date"], "date") else str(row["trade_date"])[:10],
            "close_price": float(row["close_price"]),
            "prediction": int(preds[i]),
            "probability": round(float(probs[i]), 4),
            "signal": "看涨" if preds[i] == 1 else "看跌",
        })

    predictions.sort(key=lambda x: -x["probability"])

    print("  最新预测:")
    for p in predictions:
        print(f"    {p['stock_code']}: {p['signal']} (概率: {p['probability']:.2%})")

    return predictions


def compute_cross_entropy(df, model, scaler, feature_cols):
    """计算交叉熵评估模型误差"""
    import torch.nn.functional as F
    from sklearn.metrics import log_loss

    # 用测试集计算
    test_data = df[df["trade_date"] >= "2025-01-01"]
    if len(test_data) < 100:
        return {"status": "数据不足"}

    X = test_data[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y = test_data["target"].values

    if scaler is not None and hasattr(scaler, 'transform'):
        X = scaler.transform(X)

    try:
        probs = model.predict_proba(X)[:, 1]
        # 交叉熵（log loss）
        ce = log_loss(y, np.clip(probs, 1e-7, 1-1e-7))
        # 逐日交叉熵
        daily_ce = []
        test_sorted = test_data.sort_values("trade_date")
        for date, day_data in test_sorted.groupby("trade_date"):
            if len(day_data) < 5:
                continue
            X_d = day_data[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
            y_d = day_data["target"].values
            if len(np.unique(y_d)) < 2:
                continue
            if scaler is not None and hasattr(scaler, 'transform'):
                X_d = scaler.transform(X_d)
            p_d = model.predict_proba(X_d)[:, 1]
            day_ce = log_loss(y_d, np.clip(p_d, 1e-7, 1-1e-7))
            daily_ce.append({"date": str(date)[:10], "cross_entropy": round(day_ce, 4)})

        print(f"  交叉熵 (Log Loss): {ce:.4f}")
        print(f"  逐日平均交叉熵: {np.mean([d['cross_entropy'] for d in daily_ce]):.4f}" if daily_ce else "")

        return {
            "cross_entropy": round(ce, 4),
            "daily_avg": round(np.mean([d['cross_entropy'] for d in daily_ce]), 4) if daily_ce else 0,
            "daily_std": round(np.std([d['cross_entropy'] for d in daily_ce]), 4) if daily_ce else 0,
            "daily_results": daily_ce[-10:],
        }
    except Exception as e:
        print(f"  [WARN] 交叉熵计算失败: {e}")
        return {"status": str(e)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true", help="跳过数据抓取")
    args = parser.parse_args()

    if args.skip_fetch:
        print("跳过数据抓取，直接从数据库加载...")
        run_full_pipeline(skip_fetch=True)
    else:
        run_full_pipeline()
