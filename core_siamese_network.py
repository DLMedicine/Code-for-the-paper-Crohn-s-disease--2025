"""
核心算法：孪生神经网络（Siamese Network）
用途：计算实验室指标治疗前后的差异特征
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix
from tqdm import tqdm


# ========== 1. 孪生网络编码器 ==========
class SiameseEncoder(nn.Module):
    """孪生网络的共享编码器"""
    def __init__(self, input_dim, hidden_dim=128, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim)
        )

    def forward(self, x):
        return self.net(x)


# ========== 2. 对比损失函数 ==========
def contrastive_loss(z1, z2, y, margin=1.0):
    """
    对比损失：正对距离最小化，负对距离大于margin
    Args:
        z1, z2: 嵌入向量
        y: 标签 (1=同一患者, 0=不同患者)
        margin: 负对的最小距离阈值
    """
    diff = z1 - z2
    dist_sq = torch.sum(diff * diff, dim=1)
    dist = torch.sqrt(dist_sq + 1e-9)

    pos_part = y * 0.5 * dist_sq
    neg_part = (1 - y) * 0.5 * F.relu(margin - dist).pow(2)
    loss = pos_part + neg_part
    return loss.mean()


# ========== 3. 数据集构建 ==========
class SiameseDataset(Dataset):
    """构建正对和负对数据集"""
    def __init__(self, arr_t1, arr_t2, pair_list):
        super().__init__()
        self.arr_t1 = arr_t1
        self.arr_t2 = arr_t2
        self.pairs = pair_list

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, y = self.pairs[idx]
        x_i = self.arr_t1[i].astype(np.float32)
        x_j = self.arr_t2[j].astype(np.float32)
        return x_i, x_j, np.float32(y)


def build_pairs(arr_t1, arr_t2, neg_ratio=3):
    """
    构造正对和负对
    Args:
        arr_t1, arr_t2: 治疗前后的数据
        neg_ratio: 负对/正对的比例
    Returns:
        pairs: [(i, j, label), ...]
    """
    M = arr_t1.shape[0]
    # 正对: 同一患者的前后数据
    pos_pairs = [(i, i, 1.0) for i in range(M)]

    # 负对: 随机采样不同患者
    num_neg = neg_ratio * M
    neg_pairs = []
    while len(neg_pairs) < num_neg:
        i = np.random.randint(0, M)
        j = np.random.randint(0, M)
        if i != j:
            neg_pairs.append((i, j, 0.0))

    all_pairs = pos_pairs + neg_pairs
    np.random.shuffle(all_pairs)
    return all_pairs


# ========== 4. 训练函数 ==========
def train_siamese_network(df_t1, df_t2, input_dim, device='cuda',
                          n_epochs=50, batch_size=64, lr=1e-3):
    """
    训练孪生网络
    Args:
        df_t1, df_t2: 治疗前后的DataFrame
        input_dim: 特征维度
        device: 计算设备
    Returns:
        model: 训练好的模型
        embeddings_t1, embeddings_t2: 嵌入特征
    """
    # 数据预处理
    scaler = StandardScaler()
    arr_t1 = scaler.fit_transform(df_t1.values)
    arr_t2 = scaler.transform(df_t2.values)

    # 训练/测试集划分
    N = arr_t1.shape[0]
    train_ids, test_ids = train_test_split(np.arange(N), test_size=0.2,
                                           shuffle=True, random_state=42)
    arr_t1_train, arr_t1_test = arr_t1[train_ids], arr_t1[test_ids]
    arr_t2_train, arr_t2_test = arr_t2[train_ids], arr_t2[test_ids]

    # 构建数据集
    train_pairs = build_pairs(arr_t1_train, arr_t2_train, neg_ratio=3)
    test_pairs = build_pairs(arr_t1_test, arr_t2_test, neg_ratio=3)

    train_dataset = SiameseDataset(arr_t1_train, arr_t2_train, train_pairs)
    test_dataset = SiameseDataset(arr_t1_test, arr_t2_test, test_pairs)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                            shuffle=False, pin_memory=True)

    # 初始化模型
    model = SiameseEncoder(input_dim, hidden_dim=128, emb_dim=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scaler_amp = torch.cuda.amp.GradScaler(enabled=True)

    # 训练循环
    print("开始训练孪生网络...")
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0

        for x_i, x_j, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}"):
            x_i = x_i.to(device, non_blocking=True)
            x_j = x_j.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=True):
                z_i = model(x_i)
                z_j = model(x_j)
                loss = contrastive_loss(z_i, z_j, y, margin=1.0)

            optimizer.zero_grad()
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # 测试集验证
        model.eval()
        test_loss = 0.0
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            for x_i, x_j, y in test_loader:
                x_i = x_i.to(device, non_blocking=True)
                x_j = x_j.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                z_i = model(x_i)
                z_j = model(x_j)
                loss = contrastive_loss(z_i, z_j, y, margin=1.0)
                test_loss += loss.item()

        test_loss /= len(test_loader)
        print(f"Epoch {epoch+1}: train_loss={avg_loss:.4f}, test_loss={test_loss:.4f}")

    # 提取嵌入特征
    model.eval()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        z_t1 = model(torch.tensor(arr_t1, dtype=torch.float32).to(device))
        z_t2 = model(torch.tensor(arr_t2, dtype=torch.float32).to(device))

    embeddings_t1 = z_t1.cpu().numpy()
    embeddings_t2 = z_t2.cpu().numpy()

    return model, embeddings_t1, embeddings_t2


# ========== 5. 主函数示例 ==========
if __name__ == "__main__":
    # 示例：读取数据
    df_admission = pd.read_csv('data/admission_lab.csv')  # 入院数据
    df_discharge = pd.read_csv('data/discharge_lab.csv')  # 出院数据

    # 移除ID列
    df_t1 = df_admission.drop(columns=['hadm_id'])
    df_t2 = df_discharge.drop(columns=['hadm_id'])

    # 训练网络
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, emb_t1, emb_t2 = train_siamese_network(
        df_t1, df_t2,
        input_dim=df_t1.shape[1],
        device=device,
        n_epochs=50
    )

    # 计算差异特征（治疗效果）
    diff_embeddings = emb_t2 - emb_t1

    # 保存结果
    df_diff = pd.DataFrame(diff_embeddings)
    df_diff['hadm_id'] = df_admission['hadm_id'].values
    df_diff.to_csv('output/lab_difference_network.csv', index=False)

    print("孪生网络训练完成！差异特征已保存。")
