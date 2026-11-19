"""量化平台全局配置"""
import sys
import os
from datetime import datetime

# 接入共享配置（数据库密码等敏感项统一从项目根 .env 读取）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import MYSQL_CONFIG

# ===== 数据时间范围 =====
TRAIN_END = "2023-12-31"      # 训练集截止
VAL_START = "2024-01-01"       # 验证集开始
VAL_END = "2024-12-31"         # 验证集截止
TEST_START = "2025-01-01"      # 测试集开始
TEST_END = "2025-12-31"        # 测试集截止（今天之前）

# ===== 特征配置 =====
FEATURE_WINDOWS = [5, 10, 20, 60]  # 滚动窗口天数
TARGET_DAYS = 5                      # 预测未来N天涨跌

# ===== 模型配置 =====
MODELS = {
    "logistic_regression": {"name": "逻辑回归", "type": "classification"},
    "decision_tree": {"name": "决策树", "type": "classification"},
    "random_forest": {"name": "随机森林", "type": "classification"},
    "xgboost": {"name": "XGBoost", "type": "classification"},
    "lstm": {"name": "LSTM 时序", "type": "classification"},
    "transformer": {"name": "Transformer 时序", "type": "classification"},
    "raven_moe": {"name": "RAVEN 动态感受野 MoE", "type": "classification"},
}

# ===== 路径基准（本地与容器通用）=====
# 原先各处写死 "D:/ML_Projects/quant-platform/..."，容器里路径不存在导致接口全 404。
# 统一以本文件位置为基准推导，可用环境变量 QUANT_BASE_DIR 覆盖。
BASE_DIR = os.environ.get("QUANT_BASE_DIR") or os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(BASE_DIR, "logs")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

# ===== 端口 =====
# CloudBase Run 会注入 PORT；本地默认 8770。
DASHBOARD_PORT = int(os.environ.get("PORT") or os.environ.get("DASHBOARD_PORT") or 8770)

# ===== 数据源 =====
PROXY = os.environ.get("HTTP_PROXY", "")
