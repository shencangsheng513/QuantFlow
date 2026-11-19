# quant-platform · 量化平台看板

**端口** `8770`（`start.bat` 绑 `0.0.0.0`；`web_app.py` 默认 `127.0.0.1`）· **启动** `start.bat`
· **docker-compose** heavy profile

## 路由

`/` · `/api/health` · `/api/predictions` · `/api/models` · `/api/backtest` ·
`/api/compare` · `/api/feature-importance` · `/api/pipeline-runs` ·
`/api/pending` · `/api/approvals` · `/api/approve` · `/api/active`

## 模块

`src/data_fetcher.py`（数据获取，**与其他两处重复**，见技术债）· `src/feature_engine.py` ·
`src/feature_registry.py` · `src/feature_ablation.py` · `src/backtest.py` ·
`src/daily_pipeline.py` · `src/expand_data.py` / `expand_data_sina.py` ·
`src/conformal_risk.py`（分布无关共形预测 CQR 与 95% 回撤走廊）·
`src/raven_model.py`（RAVEN 多尺度动态窗口 MoE，7-Patch 连续置信度软路由）·
`src/causality_guard.py`（时空因果防穿透、公式前视违规排查与 A-D 厚尾审计）

## 实验管理（本项目是正面参照）

已有 `model_versions` 表：`version / samples / accuracy / precision / recall / F1 / AUC / params / notes`。
**新实验优先写入该表，而不是新建 json**。

`stock-predictor` 的 6 个 trainer 散落指标是反面教材，应平移本模式。

## 依赖

`flask` `pymysql` `sqlalchemy` `requests` `scikit-learn` `pandas` `numpy` `torch`

> ⚠️ `requirements.txt` 里 `flask==3.1.1 / pymysql==1.1.1` 低于实装的 `3.1.3 / 1.2.0`；
> `scikit-learn` / `pandas` / `numpy` / `torch` 用的是宽松约束（`>=`），与锁定版并存。
> 单独 `pip install -r` 会降级前两者。

## 安全

`/api/approvals` `/api/approve` 是**写接口**，确认鉴权状态。
`start.bat` 绑 `0.0.0.0` 意味着**局域网可见**，与其余服务只绑 127.0.0.1 的姿势不同 —— 如非必需，收敛回本机。
