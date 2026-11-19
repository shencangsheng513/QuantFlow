"""Transformer 时序预测模型 - PyTorch 实现"""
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


class StockTransformer(nn.Module):
    """Transformer 时序模型"""

    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        # x: (batch, seq_len, features)
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x[:, -1, :]  # 取最后一个时间步
        return self.classifier(x).squeeze(-1)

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


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=100):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


def create_sequences(X, y, seq_len=20):
    X_seq, y_seq = [], []
    for i in range(seq_len, len(X)):
        X_seq.append(X[i - seq_len:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def train_transformer(train_df, val_df, test_df, feature_cols,
                      seq_len=10, epochs=5, batch_size=512, lr=0.001, device=None):
    """训练 Transformer 模型"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [Transformer] 设备: {device}")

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

    # 创建序列
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_len)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_len)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, seq_len)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        print("  [Transformer] 数据量不足")
        return None

    print(f"  [Transformer] 序列样本: 训练 {len(X_train_seq)}, 验证 {len(X_val_seq)}, 测试 {len(X_test_seq)}")

    train_dataset = TensorDataset(torch.FloatTensor(X_train_seq), torch.FloatTensor(y_train_seq))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_X = torch.FloatTensor(X_val_seq)
    val_y = torch.FloatTensor(y_val_seq)
    test_X = torch.FloatTensor(X_test_seq)
    test_y = torch.FloatTensor(y_test_seq)

    model = StockTransformer(
        input_size=len(feature_cols),
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.3,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.BCELoss()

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

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_pred = model(val_X.to(device)).cpu().numpy()
        test_pred = model(test_X.to(device)).cpu().numpy()

    val_metrics = {
        "accuracy": round(accuracy_score(y_val_seq, (val_pred > 0.5).astype(int)), 4),
        "precision": round(precision_score(y_val_seq, (val_pred > 0.5).astype(int), zero_division=0), 4),
        "recall": round(recall_score(y_val_seq, (val_pred > 0.5).astype(int), zero_division=0), 4),
        "f1": round(f1_score(y_val_seq, (val_pred > 0.5).astype(int), zero_division=0), 4),
        "auc": round(best_val_auc, 4),
    }
    test_metrics = {
        "accuracy": round(accuracy_score(y_test_seq, (test_pred > 0.5).astype(int)), 4),
        "precision": round(precision_score(y_test_seq, (test_pred > 0.5).astype(int), zero_division=0), 4),
        "recall": round(recall_score(y_test_seq, (test_pred > 0.5).astype(int), zero_division=0), 4),
        "f1": round(f1_score(y_test_seq, (test_pred > 0.5).astype(int), zero_division=0), 4),
        "auc": round(roc_auc_score(y_test_seq, test_pred) if len(np.unique(y_test_seq)) > 1 else 0.5, 4),
    }

    print(f"  [Transformer] 验证集: Acc={val_metrics['accuracy']:.3f} AUC={val_metrics['auc']:.3f}")
    print(f"  [Transformer] 测试集: Acc={test_metrics['accuracy']:.3f} AUC={test_metrics['auc']:.3f}")

    return {
        "model": model,
        "val": val_metrics,
        "test": test_metrics,
        "feature_cols": feature_cols,
    }


if __name__ == "__main__":
    print("Transformer 模型模块加载成功")
