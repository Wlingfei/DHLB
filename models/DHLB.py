#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn

class AdjacentResidueConv(nn.Module):
    def __init__(self, hidden_dim=512, kernel_size=3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size必须为奇数"
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=(1, kernel_size),
            stride=1,
            padding=0
        )

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape
        x_padded = nn.functional.pad(x, (self.padding, self.padding), mode='constant', value=0)
        windows = x_padded.unfold(2, self.kernel_size, 1)
        windows = self.conv(windows)
        out = windows.squeeze(-1)
        return out

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]

class ProteinLipidBinder(nn.Module):
    def __init__(self,
                 prottrans_dim=1024,
                 pssm_dim=20,
                 hhm_dim=20,
                 ss_dim=6,
                 rsa_dim=1,
                 hidden_dim=512,
                 num_heads=8,
                 num_layers=6,
                 conv_kernel_sizes=[7, 11, 15],
                 dropout=0.2):
        super().__init__()

        # Feature embedding layers
        self.prottrans_embed = nn.Sequential(
            nn.Linear(prottrans_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.pssm_embed = nn.Sequential(
            nn.Linear(pssm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.hhm_embed = nn.Sequential(
            nn.Linear(hhm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.ss_embed = nn.Sequential(
            nn.Linear(ss_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.rsa_embed = nn.Sequential(
            nn.Linear(rsa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        # 独立门控单元
        self.feature_gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid()
            ) for _ in range(5)
        ])

        # 1x1卷积降维
        self.reduce_dim = nn.Conv1d(5*hidden_dim, hidden_dim, kernel_size=1)

        # local feature
        self.adjacent_res_conv_blocks = nn.ModuleList([
            nn.Sequential(
                AdjacentResidueConv(hidden_dim=hidden_dim, kernel_size=k),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU()
            ) for k in conv_kernel_sizes
        ])

        # Multi-scale convolutional layer
        self.conv_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k//2),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU()
            ) for k in conv_kernel_sizes
        ])

        self.local_feature_gates = nn.Sequential(
                nn.Linear(hidden_dim*2, hidden_dim),
                nn.Sigmoid()
            )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim*2,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )

        self.global_feature_gates = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid()
            )

        # Positional encoding
        self.positional_encoding = SinusoidalPositionalEncoding(hidden_dim, max_len=10000)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # Cross-modal attention
        encoder_layer_2 = nn.TransformerEncoderLayer(
            d_model=hidden_dim*2,
            nhead=num_heads,
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.cross_attn = nn.TransformerEncoder(encoder_layer_2, num_layers)

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, feature_dict, mask):
        L = mask.size(1)

        # Process individual features
        prottrans = self.prottrans_embed(feature_dict['prottrans'])
        pssm = self.pssm_embed(feature_dict['pssm'])
        hhm = self.hhm_embed(feature_dict['hhm'])
        ss = self.ss_embed(feature_dict['ss'].view(feature_dict['ss'].size(0), feature_dict['ss'].size(1), -1))
        rsa = self.rsa_embed(feature_dict['rsa'].unsqueeze(-1))

        # 门控单元
        prottrans = prottrans * self.feature_gates[0](prottrans)
        pssm = pssm * self.feature_gates[1](pssm)
        hhm = hhm * self.feature_gates[2](hhm)
        ss = ss * self.feature_gates[3](ss)
        rsa = rsa * self.feature_gates[4](rsa)

        # 特征融合
        fused = torch.cat([prottrans, pssm, hhm, ss, rsa], dim=-1)
        # 降维
        fused = self.reduce_dim(fused.transpose(1,2)).transpose(1,2)

        # 多尺度卷积，捕获局部特征
        adjacent_res_conv_outs = []
        for adjacent_res_conv in self.adjacent_res_conv_blocks:
            adjacent_res_conv_outs.append(adjacent_res_conv(fused.transpose(1,2)).transpose(1,2))
        adjacent_res_conv_fused = torch.mean(torch.stack(adjacent_res_conv_outs, dim=0), dim=0)

        conv_outs = []
        for conv in self.conv_blocks:
            conv_out = conv(fused.transpose(1,2)).transpose(1,2)
            conv_outs.append(conv_out)
        conv_fused = torch.mean(torch.stack(conv_outs, dim=0), dim=0)

        local_features = torch.cat([adjacent_res_conv_fused, conv_fused], dim=-1)
        local_features = self.local_feature_gates(local_features)

        # 屏蔽
        src_key_padding_mask = ~mask

        # 使用transformer捕获全局特征
        global_features = self.positional_encoding(fused)
        global_features = self.transformer(global_features, src_key_padding_mask=src_key_padding_mask)
        global_features = self.global_feature_gates(global_features)

        # Combine features
        combined = torch.cat([local_features, global_features], dim=-1)

        # 使用多头注意力机制处理融合特征
        combined = self.cross_attn(combined, src_key_padding_mask=src_key_padding_mask)

        # Final prediction
        logits = self.predictor(combined)
        logits = logits.squeeze(-1)

        return logits
