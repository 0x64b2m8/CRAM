import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer

# ==========================
# 1. Common Layers
# ==========================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10.0 ** 4) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return x + self.pe[:x.size(1), :].unsqueeze(0)


# ==========================
# 2. Time-Series Forecasting Models
# ==========================

class LSTMModel(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=64, num_layers=2, output_dim=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: [batch, seq_len, input_dim]
        out, _ = self.lstm(x)
        # 取最后一个时间步预测下一步的收益率
        return self.fc(out[:, -1, :])


class TransformerBaseline(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super(TransformerBaseline, self).__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.decoder = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        # Pooling: Mean of all sequence steps or just last step
        x = x.mean(dim=1)
        return self.decoder(x)


class InformerBaseline(nn.Module):
    """Simplified Informer: Uses ProbSparse Attention concept (simulated via standard attention with aggressive dropout/masking for baseline purpose)"""

    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super(InformerBaseline, self).__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        # Informer 核心是 ProbSparse Self-Attention，这里用标准 Transformer 模拟其 Encoder 结构，但层数更深
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128, batch_first=True, dropout=0.2)
        self.encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.fc = nn.Sequential(nn.Linear(d_model, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        x = self.input_proj(x) * math.sqrt(x.shape[-1])
        x = self.pos_encoder(x)
        x = self.encoder(x)
        return self.fc(x[:, -1, :])


class AutoFormerBaseline(nn.Module):
    """Simplified AutoFormer: Focuses on Decomposition and Auto-Correlation (Simulated)"""

    def __init__(self, input_dim, d_model=64):
        super(AutoFormerBaseline, self).__init__()
        # 简单的趋势分解
        self.moving_avg = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)
        self.input_proj = nn.Linear(input_dim, d_model)
        # 模拟 AutoCorrelation 机制的注意力
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # Decomposition Trend
        trend = self.moving_avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend

        embed = self.input_proj(seasonal)
        # Auto-correlation simulation
        attn_out, _ = self.attn(embed, embed, embed)

        out = attn_out[:, -1, :]
        return self.fc(out)


class PatchTSTBaseline(nn.Module):
    """
    PatchTST: Segment time series into patches, treat as tokens.
    """

    def __init__(self, input_dim, seq_len, patch_len=4, stride=4, d_model=64):
        super(PatchTSTBaseline, self).__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        # 计算 patch 数量
        self.num_patches = (seq_len - patch_len) // stride + 1

        # Linear projection of flattened patches
        self.patch_proj = nn.Linear(patch_len * input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model))

        # Backbone
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.head = nn.Linear(d_model * self.num_patches, 1)

    def forward(self, x):
        # x: [batch, seq_len, features]
        batch_size = x.shape[0]

        # 1. Patching
        patches = []
        for i in range(self.num_patches):
            start = i * self.stride
            end = start + self.patch_len
            patch = x[:, start:end, :].reshape(batch_size, -1)  # Flatten features
            patches.append(patch)

        x_p = torch.stack(patches, dim=1)  # [batch, num_patches, patch_len*features]

        # 2. Embedding
        x_emb = self.patch_proj(x_p) + self.pos_embed

        # 3. Transformer
        x_enc = self.encoder(x_emb)

        # 4. Flatten & Head
        out = self.head(x_enc.reshape(batch_size, -1))
        return out


class QNetwork(nn.Module):
    """标准的 Q 网络 (用于 DQN)"""
    def __init__(self, input_dim, action_dim=3):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(input_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, action_dim), std=1.0)
        )
    def forward(self, x):
        return self.net(x)

class ActorCritic(nn.Module):
    """标准的 Actor-Critic (用于 PPO)"""
    def __init__(self, input_dim, action_dim=3):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(input_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01)
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(input_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0)
        )
    def forward(self, x):
        return self.actor(x), self.critic(x)

class SoftQNetwork(nn.Module):
    """用于 SAC 的双 Q 网络 (Twin Critic)"""
    def __init__(self, input_dim, action_dim=3):
        super(SoftQNetwork, self).__init__()
        # Q1
        self.net1 = nn.Sequential(
            layer_init(nn.Linear(input_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, action_dim), std=1.0)
        )
        # Q2
        self.net2 = nn.Sequential(
            layer_init(nn.Linear(input_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, action_dim), std=1.0)
        )

    def forward(self, x):
        q1 = self.net1(x)
        q2 = self.net2(x)
        return q1, q2
