"""LSTM 时序预测模型 - PyTorch 实现"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _tlib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(_tlib):
        try:
            _dll_h = os.add_dll_directory(_tlib)
        except Exception:
            pass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score


class StockLSTM(nn.Module):
    """LSTM + Attention 时序模型"""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.attention = nn.Linear(hidden_size, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)

        # Attention
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden)

        output = self.classifier(context)
        return output.squeeze(-1)

    def predict_proba(self, X):
        self.eval()
        with torch.no_grad():
            t = torch.as_tensor(X, dtype=torch.float32)
            if t.dim() == 2:
                t = t.unsqueeze(1)
            device = next(self.parameters()).device
            t = t.to(device)
            p1 = self.forward(t).cpu().numpy().reshape(-1)
            p0 = 1.0 - p1
            return np.column_stack([p0, p1])

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba > 0.5).astype(int)


def create_sequences(X, y, seq_len=20):
    """将特征矩阵转为序列数据"""
    X_seq, y_seq = [], []
    for i in range(seq_len, len(X)):
        X_seq.append(X[i - seq_len:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def train_lstm(train_df, val_df, test_df, feature_cols,
               seq_len=10, epochs=8, batch_size=512, lr=0.002, device=None):
    """
    训练 LSTM 模型

    返回: {
        "model": model_object,
        "val": metrics,
        "test": metrics,
        "feature_cols": feature_cols
    }
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [LSTM] 设备: {device}")

    # 准备数据
    X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)
    y_train = train_df["target"].values.astype(np.float32)
    X_val = val_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)
    y_val = val_df["target"].values.astype(np.float32)
    X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values.astype(np.float32)
    y_test = test_df["target"].values.astype(np.float32)

    # 标准化
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print(f"  [LSTM] 特征维度: {len(feature_cols)}, 序列长度: {seq_len}")
    print(f"  [LSTM] 训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")

    # 创建序列
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_len)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_len)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, seq_len)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        print("  [LSTM] 数据量不足，无法创建序列")
        return None

    print(f"  [LSTM] 序列样本: 训练 {len(X_train_seq)}, 验证 {len(X_val_seq)}, 测试 {len(X_test_seq)}")

    # 转为 Tensor
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_seq),
        torch.FloatTensor(y_train_seq),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_X = torch.FloatTensor(X_val_seq)
    val_y = torch.FloatTensor(y_val_seq)
    test_X = torch.FloatTensor(X_test_seq)
    test_y = torch.FloatTensor(y_test_seq)

    # 建模
    model = StockLSTM(
        input_size=len(feature_cols),
        hidden_size=64,
        num_layers=2,
        dropout=0.3,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.BCELoss()

    # 训练
    best_val_auc = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # 验证
        model.eval()
        with torch.no_grad():
            val_pred = model(val_X.to(device)).cpu().numpy()
        val_auc = roc_auc_score(y_val_seq, val_pred) if len(np.unique(y_val_seq)) > 1 else 0.5
        scheduler.step(-val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: loss={total_loss/len(train_loader):.4f}, val_AUC={val_auc:.4f}")

    # 加载最优模型
    if best_state:
        model.load_state_dict(best_state)

    # 测试集评估
    model.eval()
    with torch.no_grad():
        val_pred = model(val_X.to(device)).cpu().numpy()
        test_pred = model(test_X.to(device)).cpu().numpy()

    val_pred_binary = (val_pred > 0.5).astype(int)
    test_pred_binary = (test_pred > 0.5).astype(int)

    val_metrics = {
        "accuracy": round(accuracy_score(y_val_seq, val_pred_binary), 4),
        "precision": round(precision_score(y_val_seq, val_pred_binary, zero_division=0), 4),
        "recall": round(recall_score(y_val_seq, val_pred_binary, zero_division=0), 4),
        "f1": round(f1_score(y_val_seq, val_pred_binary, zero_division=0), 4),
        "auc": round(best_val_auc, 4),
    }
    test_metrics = {
        "accuracy": round(accuracy_score(y_test_seq, test_pred_binary), 4),
        "precision": round(precision_score(y_test_seq, test_pred_binary, zero_division=0), 4),
        "recall": round(recall_score(y_test_seq, test_pred_binary, zero_division=0), 4),
        "f1": round(f1_score(y_test_seq, test_pred_binary, zero_division=0), 4),
        "auc": round(roc_auc_score(y_test_seq, test_pred) if len(np.unique(y_test_seq)) > 1 else 0.5, 4),
    }

    print(f"  [LSTM] 验证集: Acc={val_metrics['accuracy']:.3f} AUC={val_metrics['auc']:.3f}")
    print(f"  [LSTM] 测试集: Acc={test_metrics['accuracy']:.3f} AUC={test_metrics['auc']:.3f}")

    # 包装为 sklearn 风格的接口
    model.eval()
    model.device = device
    model.mean = mean
    model.std = std
    model.seq_len = seq_len
    model.feature_cols = feature_cols

    return {
        "model": model,
        "val": val_metrics,
        "test": test_metrics,
        "feature_cols": feature_cols,
        "scaler_mean": mean,
        "scaler_std": std,
    }


if __name__ == "__main__":
    print("LSTM 模型模块加载成功")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
