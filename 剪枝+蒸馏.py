#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
🎯 UNI专用剪枝+蒸馏Pipeline（精简版）
================================================================================
专为 UNI (ViT-Large/24层/16头/FFN=4×dim) 定制
目标：精度损失 <1%，推理加速 2-3×，模型体积 ↓50%+

流程：
  Step1: 结构化剪枝（粗压缩）→ 加速 ~1.5×，精度掉 ~1.5%
  Step2: 知识蒸馏（精修精度）→ 精度恢复，最多掉 0.3-0.7%

使用方法：
    # 完整流程
    python 剪枝蒸馏_修改版.py --stage all

    # 单独阶段
    python 剪枝蒸馏_修改版.py --stage prune     # 结构化剪枝
    python 剪枝蒸馏_修改版.py --stage distill   # 知识蒸馏

    # 测试模式
    python 剪枝蒸馏_修改版.py --test
================================================================================
"""

import os
import sys
import warnings
import copy
import json
import time
import argparse
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
from tqdm import tqdm
import multiprocessing as mp

# 尝试导入timm
try:
    import timm

    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("⚠️ timm不可用，将使用模拟模型")

print("=" * 80)
print("🎯 UNI专用剪枝+蒸馏Pipeline（精简版）")
print("=" * 80)


# =============================================================================
# 第一部分: 设备初始化与配置
# =============================================================================

def init_device():
    """初始化计算设备：昇腾NPU > CUDA > CPU"""
    # 尝试昇腾NPU
    try:
        import torch_npu
        torch.npu.set_compile_mode(jit_compile=False)
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        torch.npu.manual_seed(42)
        print(f"✅ 运行在昇腾910 NPU: {device}")
        return device, "npu"
    except ImportError:
        pass

    # 尝试CUDA
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.manual_seed(42)
        print(f"✅ 运行在CUDA GPU: {device}")
        return device, "cuda"

    # 使用CPU
    device = torch.device("cpu")
    print(f"⚠️ 运行在CPU: {device}")
    return device, "cpu"


device, device_type = init_device()

# UNI专用配置 - 关键改动：模型路径指向train2.py生成的最佳模型
UNI_CONFIG = {
    # 路径配置 - 🔴 关键改动：指向train2.py生成的最佳模型
    "model_path": "/home/ma-user/work/output/best_model_v2.pth",
    "data_path": "/home/ma-user/work/patches_v2/final_datasets_v2.pkl",
    "output_dir": "/home/ma-user/work/uni_pipeline_output",

    # 原始模型配置
    "original": {
        "num_layers": 24,
        "num_heads": 16,
        "hidden_dim": 1024,
        "mlp_ratio": 4,
        "num_classes": 4,
        "layer_indices": [8, 16, 23],
        "img_size": 224,
        "patch_size": 16,
    },

    # Step1: 结构化剪枝配置
    "pruning": {
        "hard_pruning": True,

        "layer_pruning": {
            "enabled": True,
            "layers_to_remove": [22, 23],
        },

        "head_pruning": {
            "enabled": True,
            "use_specific_heads": True,
            "heads_to_prune_per_layer": {
                "0": [6, 0, 12, 7, 3, 9],
                "1": [15, 7, 14, 9, 2, 5],
                "2": [8, 9, 1, 13, 4, 11],
                "3": [8, 7, 14, 6, 10, 3],
                "4": [4, 7, 15, 12, 1, 8],
                "5": [8, 10, 13, 5, 0, 11],
                "6": [6, 14, 9, 8, 2, 12],
                "7": [6, 9, 0, 13, 5, 10],
                "8": [10, 0, 7, 14],
                "9": [13, 3, 8, 6],
                "10": [15, 1, 9, 4],
                "11": [12, 6, 2, 11],
                "12": [3, 0, 10, 7],
                "13": [5, 15, 0, 8],
                "14": [13, 1, 14, 9],
                "15": [12, 9, 0, 5],
                "16": [10, 6],
                "17": [15, 0],
                "18": [8, 9],
                "19": [2, 7],
                "20": [15, 7],
                "21": [2, 1],
            },
        },

        "ffn_pruning": {
            "enabled": True,
            "strategy": "magnitude",
            "only_pruned_layers": True,
            "keep_ratio_by_layer_group": {
                "layer_0_7": 0.75,
                "layer_8_15": 0.80,
                "layer_16_21": 0.85,
            },
            "default_keep_ratio": 0.75,
        },

        "token_pruning": {
            "enabled": False,
        },
    },

    # Step2: 知识蒸馏配置
    "distillation": {
        "enabled": True,
        "epochs": 20,
        "lr": 1e-5,
        "warmup_steps": 200,
        "temperature": 4.0,
        "weight_decay": 1e-4,
        "loss_weights": {
            "logits": 0.3,
            "feature": 0.4,
            "attention": 0.3,
        },
        "feature_distill": {
            "layers": [-3, -2, -1],
        },
    },

    # 微调配置
    "fine_tuning": {
        "enabled": True,
        "epochs": 10,
        "lr": 1e-5,
        "warmup_steps": 100,
    },

    # 验证配置
    "validation": {
        "metric": "cosine_similarity",
        "threshold": 0.95,
        "test_samples": 100,
    },

    # 训练配置 - 🔴 关键改动：早停patience从20改为5
    "training": {
        "batch_size": 16,
        "num_workers": min(6, mp.cpu_count()),
        "eval_samples": 500,
        "gradient_clip": 1.0,
        "pin_memory": device_type != 'cpu',
        "prefetch_factor": 3,
        "persistent_workers": True,
        "patience": 5,  # 🔴 改动：从20改为5，早停更激进
        "min_delta": 0.001,
    },
}

# 剪枝后的模型配置
PRUNED_CONFIG = {
    "num_layers": 22,
    "num_heads_per_layer": {
        **{i: 16 for i in range(8)},
        **{i: 14 for i in range(8, 16)},
        **{i: 12 for i in range(16, 22)},
    },
    "hidden_dim": 1024,
    "mlp_dim": 3072,
    "num_classes": 4,
    "layer_indices": [8, 16, 21],
}


# =============================================================================
# 第二部分: 原始模型定义
# =============================================================================

class PyramidFeatureExtractor(nn.Module):
    """金字塔特征提取器"""

    def __init__(self, backbone, layer_indices=[8, 16, 23]):
        super().__init__()
        self.backbone = backbone
        self.layer_indices = layer_indices
        self.features = {}
        self.hooks = []

        for idx in layer_indices:
            hook = self.backbone.blocks[idx].register_forward_hook(
                FeatureHook(self, idx)  # ✅ 使用可pickle的FeatureHook类
            )
            self.hooks.append(hook)

    def forward(self, x):
        self.features = {}
        _ = self.backbone(x)

        layer_features = []
        for idx in self.layer_indices:
            feat = self.features[idx]
            pooled_feat = feat.mean(dim=1)
            layer_features.append(pooled_feat)

        fused_feat = torch.cat(layer_features, dim=1)

        return {
            'shallow': layer_features[0],
            'middle': layer_features[1],
            'deep': layer_features[2],
            'fused': fused_feat
        }

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()


class OptimizedPyramidModel(nn.Module):
    """原始UNI模型 - ViT-Large + 金字塔特征提取 + 多尺度分类器"""

    def __init__(self, num_classes=4, pretrained=False):
        super().__init__()

        if TIMM_AVAILABLE:
            self.backbone = timm.create_model(
                'vit_large_patch16_224',
                pretrained=pretrained,
                init_values=1e-5,
                num_classes=0,
                dynamic_img_size=True
            )
        else:
            self.backbone = self._create_mock_backbone()

        self.feature_extractor = PyramidFeatureExtractor(
            self.backbone,
            [8, 16, 23]
        )

        # 多尺度分类器
        self.shallow_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(1024, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        self.middle_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(1024, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        self.deep_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(1024, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        self.pyramid_fusion_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(3072, 256),
            nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(128, num_classes)
        )

    def _create_mock_backbone(self):
        """创建模拟backbone用于测试"""

        class MockBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = nn.Linear(768, 1024)
                self.cls_token = nn.Parameter(torch.zeros(1, 1, 1024))
                self.blocks = nn.ModuleList([
                    nn.TransformerEncoderLayer(1024, 16, 4096, batch_first=True)
                    for _ in range(24)
                ])

            def forward(self, x):
                B = x.shape[0]
                x = x.view(B, -1)[:, :768]
                if x.shape[1] < 768:
                    x = F.pad(x, (0, 768 - x.shape[1]))
                x = self.patch_embed(x)
                x = x.unsqueeze(1)
                cls_token = self.cls_token.expand(B, -1, -1)
                x = torch.cat([cls_token, x], dim=1)
                for block in self.blocks:
                    x = block(x)
                return x

        return MockBackbone()

    def forward(self, x):
        features = self.feature_extractor(x)
        return {
            'shallow': self.shallow_classifier(features['shallow']),
            'middle': self.middle_classifier(features['middle']),
            'deep': self.deep_classifier(features['deep']),
            'fusion': self.pyramid_fusion_classifier(features['fused'])
        }


# =============================================================================
# 第三部分: 硬剪枝器
# =============================================================================

class PatchedAttention(nn.Module):
    """可pickle的Attention类 - 替代闭包函数"""
    def __init__(self, original_attn):
        super().__init__()
        self.qkv = original_attn.qkv
        self.proj = original_attn.proj
        self.attn_drop = original_attn.attn_drop
        self.proj_drop = original_attn.proj_drop
        self.num_heads = original_attn.num_heads
        self.head_dim = original_attn.head_dim
        self.scale = original_attn.scale
        
        # 保存norm、q_norm、k_norm（如果存在）
        self.norm = original_attn.norm if hasattr(original_attn, 'norm') else None
        self.q_norm = original_attn.q_norm if hasattr(original_attn, 'q_norm') else None
        self.k_norm = original_attn.k_norm if hasattr(original_attn, 'k_norm') else None
    
    def forward(self, x, attn_mask=None):
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        q = self.q_norm(q) if self.q_norm is not None else q
        k = self.k_norm(k) if self.k_norm is not None else k
        
        attn_weight = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn_weight = attn_weight + attn_mask
        attn_weight = attn_weight.softmax(dim=-1)
        attn_weight = self.attn_drop(attn_weight)
        
        x_attn = (attn_weight @ v).transpose(1, 2).reshape(B, N, self.num_heads * self.head_dim)
        
        x_attn = self.norm(x_attn) if self.norm is not None else x_attn
        x_attn = self.proj(x_attn)
        x_attn = self.proj_drop(x_attn)
        
        return x_attn


class FeatureHook:
    """可pickle的特征提取Hook类"""
    def __init__(self, feature_extractor, layer_idx):
        self.feature_extractor = feature_extractor
        self.layer_idx = layer_idx
    
    def __call__(self, module, input, output):
        self.feature_extractor.features[self.layer_idx] = output


class UNIHardPruner:
    """UNI专用硬剪枝器 - 实际删除权重和层"""

    def __init__(self, model: nn.Module, config: Dict):
        self.model = model
        self.config = config
        self.pruning_records = {
            'heads': {},
            'ffn': {},
            'layers': {},
            'params_before': 0,
            'params_after': 0
        }
        self._count_params_before()

    def _count_params_before(self):
        """统计剪枝前的参数量"""
        total = 0
        for param in self.model.parameters():
            total += param.numel()
        self.pruning_records['params_before'] = total
        print(f"📊 剪枝前参数量: {total:,}")

    def hard_prune_attention_heads(self, block_idx: int, heads_to_prune: List[int]) -> Dict:
        """硬剪枝注意力头"""
        block = self.model.backbone.blocks[block_idx]
        num_heads = 16
        head_dim = 64
        hidden_dim = 1024

        heads_to_prune = sorted(list(set(heads_to_prune)))
        heads_to_keep = sorted([h for h in range(num_heads) if h not in heads_to_prune])
        new_num_heads = len(heads_to_keep)

        if new_num_heads == 0:
            print(f"⚠️ Block {block_idx}: 不能删除所有头!")
            return {'block_idx': block_idx, 'error': 'cannot prune all heads'}

        with torch.no_grad():
            old_qkv_weight = block.attn.qkv.weight.data.clone()
            old_qkv_bias = block.attn.qkv.bias.data.clone() if block.attn.qkv.bias is not None else None
            old_proj_weight = block.attn.proj.weight.data.clone()
            old_proj_bias = block.attn.proj.bias.data.clone() if block.attn.proj.bias is not None else None

            device = old_qkv_weight.device
            dtype = old_qkv_weight.dtype

            new_qkv_weight = torch.zeros(3 * new_num_heads * head_dim, hidden_dim, dtype=dtype, device=device)
            new_qkv_bias = torch.zeros(3 * new_num_heads * head_dim, dtype=dtype,
                                       device=device) if old_qkv_bias is not None else None
            new_proj_weight = torch.zeros(hidden_dim, new_num_heads * head_dim, dtype=dtype, device=device)
            new_proj_bias = torch.zeros(hidden_dim, dtype=dtype, device=device) if old_proj_bias is not None else None

            for new_idx, old_idx in enumerate(heads_to_keep):
                old_start = old_idx * head_dim
                old_end = (old_idx + 1) * head_dim
                new_start = new_idx * head_dim
                new_end = (new_idx + 1) * head_dim

                new_qkv_weight[new_start:new_end, :] = old_qkv_weight[old_start:old_end, :]
                new_qkv_weight[new_num_heads * head_dim + new_start:new_num_heads * head_dim + new_end, :] = \
                    old_qkv_weight[num_heads * head_dim + old_start:num_heads * head_dim + old_end, :]
                new_qkv_weight[2 * new_num_heads * head_dim + new_start:2 * new_num_heads * head_dim + new_end, :] = \
                    old_qkv_weight[2 * num_heads * head_dim + old_start:2 * num_heads * head_dim + old_end, :]

                if new_qkv_bias is not None:
                    new_qkv_bias[new_start:new_end] = old_qkv_bias[old_start:old_end]
                    new_qkv_bias[new_num_heads * head_dim + new_start:new_num_heads * head_dim + new_end] = \
                        old_qkv_bias[num_heads * head_dim + old_start:num_heads * head_dim + old_end]
                    new_qkv_bias[2 * new_num_heads * head_dim + new_start:2 * new_num_heads * head_dim + new_end] = \
                        old_qkv_bias[2 * num_heads * head_dim + old_start:2 * num_heads * head_dim + old_end]

                new_proj_weight[:, new_start:new_end] = old_proj_weight[:, old_start:old_end]

            if new_proj_bias is not None and old_proj_bias is not None:
                new_proj_bias[:] = old_proj_bias[:]

            new_qkv = nn.Linear(hidden_dim, 3 * new_num_heads * head_dim, bias=old_qkv_bias is not None)
            new_proj = nn.Linear(new_num_heads * head_dim, hidden_dim, bias=True)

            new_qkv.weight = nn.Parameter(new_qkv_weight, requires_grad=True)
            if new_qkv_bias is not None:
                new_qkv.bias = nn.Parameter(new_qkv_bias, requires_grad=True)

            new_proj.weight = nn.Parameter(new_proj_weight, requires_grad=True)
            new_proj.bias = nn.Parameter(new_proj_bias, requires_grad=True)

            block.attn.qkv = new_qkv
            block.attn.proj = new_proj

            if hasattr(block.attn, 'num_heads'):
                block.attn.num_heads = new_num_heads
            if hasattr(block.attn, 'head_dim'):
                block.attn.head_dim = head_dim
            if hasattr(block.attn, 'scale'):
                block.attn.scale = head_dim ** -0.5

        record = {
            'block_idx': block_idx,
            'original_heads': num_heads,
            'pruned_heads': len(heads_to_prune),
            'kept_heads': new_num_heads,
            'heads_to_prune': heads_to_prune,
            'heads_to_keep': heads_to_keep,
        }

        self.pruning_records['heads'][block_idx] = record
        print(f"  ✅ Block {block_idx}: 硬剪枝 {len(heads_to_prune)}个头 (保留{new_num_heads}头)")

        return record

    def hard_prune_all_heads(self) -> Dict:
        """执行所有层的注意力头硬剪枝"""
        print("\n🔧 执行Attention Head硬剪枝...")

        head_config = self.config["pruning"]["head_pruning"]

        if head_config.get("use_specific_heads", False) and "heads_to_prune_per_layer" in head_config:
            heads_per_layer = head_config["heads_to_prune_per_layer"]

            for layer_key, heads_to_prune in heads_per_layer.items():
                block_idx = int(layer_key)
                if block_idx < len(self.model.backbone.blocks):
                    self.hard_prune_attention_heads(block_idx, heads_to_prune)

        total_pruned = sum(r['pruned_heads'] for r in self.pruning_records['heads'].values())
        total_original = sum(r['original_heads'] for r in self.pruning_records['heads'].values())

        self._patch_attention_forward()

        print(
            f"\n📊 Head硬剪枝统计: 共剪枝 {total_pruned}/{total_original} 个头 ({total_pruned / total_original * 100:.1f}%)")

        return self.pruning_records['heads']

    def _patch_attention_forward(self):
        """替换Attention的forward方法 - 使用可pickle的PatchedAttention类"""
        print("\n🔧 替换Attention forward方法...")

        for block_idx, block in enumerate(self.model.backbone.blocks):
            attn = block.attn
            # 使用PatchedAttention类替代闭包函数
            patched_attn = PatchedAttention(attn)
            block.attn = patched_attn

        print("  ✅ 所有Attention forward方法替换完成")

    def hard_prune_ffn_width(self) -> Dict:
        """硬剪枝FFN宽度"""
        print(f"\n🔧 执行FFN宽度硬剪枝...")

        hidden_dim = self.config["original"]["hidden_dim"]
        old_mlp_dim = hidden_dim * 4

        ffn_config = self.config["pruning"]["ffn_pruning"]
        use_layer_groups = "keep_ratio_by_layer_group" in ffn_config
        only_pruned_layers = ffn_config.get("only_pruned_layers", False)
        pruned_layer_indices = set(int(k) for k in self.pruning_records['heads'].keys()) if only_pruned_layers else None

        if only_pruned_layers:
            print(f"  ℹ️ 只在头剪枝的层上做FFN剪枝: {sorted(pruned_layer_indices)}")

        ffn_pruned_count = 0

        for block_idx, block in enumerate(self.model.backbone.blocks):
            if not hasattr(block, 'mlp') or not hasattr(block.mlp, 'fc1'):
                continue

            if only_pruned_layers and block_idx not in pruned_layer_indices:
                continue

            if use_layer_groups:
                keep_ratio = self._get_ffn_keep_ratio(block_idx)
            else:
                keep_ratio = ffn_config.get("default_keep_ratio", 0.85)

            new_mlp_dim = int(old_mlp_dim * keep_ratio)

            if new_mlp_dim >= old_mlp_dim:
                continue

            fc1_weight = block.mlp.fc1.weight.data
            fc2_weight = block.mlp.fc2.weight.data
            fc1_bias = block.mlp.fc1.bias.data if block.mlp.fc1.bias is not None else None
            fc2_bias = block.mlp.fc2.bias.data if block.mlp.fc2.bias is not None else None

            device = fc1_weight.device
            dtype = fc1_weight.dtype

            channel_importance = []
            for c in range(fc1_weight.shape[0]):
                in_norm = torch.norm(fc1_weight[c, :], p=1).item()
                out_norm = torch.norm(fc2_weight[:, c], p=1).item()
                importance = in_norm + out_norm
                channel_importance.append(importance)

            sorted_indices = np.argsort(channel_importance)
            channels_to_keep = sorted(sorted_indices[-new_mlp_dim:].tolist())

            with torch.no_grad():
                new_fc1_weight = fc1_weight[channels_to_keep, :].clone()
                new_fc2_weight = fc2_weight[:, channels_to_keep].clone()
                new_fc1_bias = fc1_bias[channels_to_keep].clone() if fc1_bias is not None else None

                new_fc1 = nn.Linear(hidden_dim, new_mlp_dim, bias=fc1_bias is not None)
                new_fc2 = nn.Linear(new_mlp_dim, hidden_dim, bias=fc2_bias is not None)

                new_fc1.weight = nn.Parameter(new_fc1_weight, requires_grad=True)
                if new_fc1_bias is not None:
                    new_fc1.bias = nn.Parameter(new_fc1_bias, requires_grad=True)

                new_fc2.weight = nn.Parameter(new_fc2_weight, requires_grad=True)
                if fc2_bias is not None:
                    new_fc2.bias = nn.Parameter(fc2_bias.clone(), requires_grad=True)

                block.mlp.fc1 = new_fc1
                block.mlp.fc2 = new_fc2

            self.pruning_records['ffn'][block_idx] = {
                'old_dim': old_mlp_dim,
                'new_dim': new_mlp_dim,
                'keep_ratio': keep_ratio,
                'pruned_channels': old_mlp_dim - new_mlp_dim,
            }
            ffn_pruned_count += 1

        print(f"  ✅ FFN硬剪枝完成: 共剪枝 {ffn_pruned_count} 层")

        return self.pruning_records['ffn']

    def _get_ffn_keep_ratio(self, layer_idx: int) -> float:
        """根据层索引获取FFN保留比例"""
        ffn_config = self.config["pruning"]["ffn_pruning"]
        keep_ratios = ffn_config.get("keep_ratio_by_layer_group", {})

        for group_key, ratio in keep_ratios.items():
            parts = group_key.replace("layer_", "").split("_")
            if len(parts) == 2:
                start, end = int(parts[0]), int(parts[1])
                if start <= layer_idx <= end:
                    return ratio

        return ffn_config.get("default_keep_ratio", 0.85)

    def hard_prune_layers(self, layers_to_remove: List[int]) -> Dict:
        """硬剪枝层 - 实际删除整个transformer block"""
        print(f"\n🔧 执行Layer硬剪枝: 删除层 {layers_to_remove}...")

        layers_to_remove = sorted(layers_to_remove, reverse=True)
        original_num_layers = len(self.model.backbone.blocks)

        self.model.feature_extractor.remove_hooks()

        for layer_idx in layers_to_remove:
            if layer_idx < len(self.model.backbone.blocks):
                del self.model.backbone.blocks[layer_idx]
                print(f"  🗑️ 删除层 {layer_idx}")

        new_num_layers = len(self.model.backbone.blocks)

        original_indices = list(self.config["original"]["layer_indices"])

        new_indices = []
        for idx in original_indices:
            shift = sum(1 for r in layers_to_remove if r < idx)
            new_idx = idx - shift
            if new_idx >= 0 and new_idx < new_num_layers:
                new_indices.append(new_idx)

        new_indices = sorted(list(set(new_indices)))
        while len(new_indices) < 3:
            for candidate in [new_num_layers // 4, new_num_layers // 2, new_num_layers - 1]:
                if candidate not in new_indices and candidate >= 0:
                    new_indices.append(candidate)
                    break
            new_indices = sorted(list(set(new_indices)))
        new_indices = new_indices[:3]

        self.model.feature_extractor.layer_indices = new_indices
        self.model.feature_extractor.hooks = []
        for idx in new_indices:
            if idx < len(self.model.backbone.blocks):
                hook = self.model.backbone.blocks[idx].register_forward_hook(
                    FeatureHook(self.model.feature_extractor, idx)  # ✅ 使用可pickle的FeatureHook类
                )
                self.model.feature_extractor.hooks.append(hook)

        print(f"  ✅ 更新特征提取层: {original_indices} → {new_indices}")
        print(f"  ✅ 层数: {original_num_layers} → {new_num_layers}")

        self.pruning_records['layers'] = {
            'original_layers': original_num_layers,
            'layers_removed': layers_to_remove,
            'remaining_layers': new_num_layers,
            'original_layer_indices': original_indices,
            'new_layer_indices': new_indices
        }

        return self.pruning_records['layers']

    def hard_prune_model(self) -> Dict:
        """执行完整的硬剪枝"""
        print("\n" + "=" * 80)
        print("📍 Step1: 硬剪枝 (实际删除权重和层)")
        print("=" * 80)

        if self.config["pruning"]["head_pruning"]["enabled"]:
            self.hard_prune_all_heads()

        if self.config["pruning"]["ffn_pruning"]["enabled"]:
            self.hard_prune_ffn_width()

        if self.config["pruning"]["layer_pruning"]["enabled"]:
            self.hard_prune_layers(self.config["pruning"]["layer_pruning"]["layers_to_remove"])

        self._count_params_after()

        return self.pruning_records

    def _count_params_after(self):
        """统计剪枝后的参数量"""
        total = 0
        for param in self.model.parameters():
            total += param.numel()
        self.pruning_records['params_after'] = total

        params_before = self.pruning_records['params_before']
        params_removed = params_before - total
        reduction_ratio = params_removed / params_before * 100 if params_before > 0 else 0

        print(f"\n📊 剪枝后参数量: {total:,}")
        print(f"📊 参数减少: {params_removed:,} ({reduction_ratio:.2f}%)")

    def get_pruned_model(self) -> nn.Module:
        """获取剪枝后的模型"""
        return self.model

    def save_pruned_model(self, save_path: str):
        """保存剪枝后的模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'pruning_records': self.pruning_records,
            'config': self.config
        }, save_path)
        print(f"💾 剪枝模型已保存: {save_path}")


# =============================================================================
# 第四部分: 知识蒸馏
# =============================================================================

class UNIDistillationLoss(nn.Module):
    """UNI专用三路蒸馏损失"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.temperature = config["distillation"]["temperature"]
        self.weights = config["distillation"]["loss_weights"]
        self.ce_loss = nn.CrossEntropyLoss()

    def logits_distillation(self, student_logits: torch.Tensor,
                            teacher_logits: torch.Tensor) -> torch.Tensor:
        """软标签蒸馏（KL散度）"""
        student_logits = torch.clamp(student_logits, min=-100, max=100)
        teacher_logits = torch.clamp(teacher_logits, min=-100, max=100)

        soft_loss = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
            reduction='batchmean'
        ) * (self.temperature ** 2)

        return soft_loss

    def feature_distillation(self, student_features: Dict[str, torch.Tensor],
                             teacher_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """特征蒸馏（最后3层特征MSE）"""
        total_loss = 0.0
        num_layers = 0

        for key in student_features.keys():
            if key in teacher_features:
                s_feat = student_features[key]
                t_feat = teacher_features[key]

                if s_feat.shape != t_feat.shape:
                    if s_feat.shape[1] < t_feat.shape[1]:
                        t_feat = t_feat[:, :s_feat.shape[1]]
                    elif s_feat.shape[1] > t_feat.shape[1]:
                        s_feat = s_feat[:, :t_feat.shape[1]]

                loss = F.mse_loss(s_feat, t_feat)
                total_loss += loss
                num_layers += 1

        return total_loss / max(num_layers, 1)

    def attention_distillation(self, student_attentions: List[torch.Tensor],
                               teacher_attentions: List[torch.Tensor]) -> torch.Tensor:
        """注意力蒸馏（每层注意力图MSE）"""
        total_loss = 0.0
        num_layers = min(len(student_attentions), len(teacher_attentions))

        for i in range(num_layers):
            s_attn = student_attentions[i]
            t_attn = teacher_attentions[i]

            if s_attn.shape != t_attn.shape:
                min_h = min(s_attn.shape[1], t_attn.shape[1])
                s_attn = s_attn[:, :min_h]
                t_attn = t_attn[:, :min_h]

            loss = F.mse_loss(s_attn, t_attn)
            total_loss += loss

        return total_loss / max(num_layers, 1)

    def forward(self, student_outputs: Dict, teacher_outputs: Dict,
                targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """计算三路蒸馏损失"""
        losses = {}

        logits_loss = self.logits_distillation(
            student_outputs['fusion'],
            teacher_outputs['fusion']
        )
        losses['logits'] = logits_loss

        hard_loss = self.ce_loss(student_outputs['fusion'], targets)
        losses['hard'] = hard_loss

        if 'features' in student_outputs and 'features' in teacher_outputs:
            feature_loss = self.feature_distillation(
                student_outputs['features'],
                teacher_outputs['features']
            )
            losses['feature'] = feature_loss
        else:
            feature_loss = 0
            losses['feature'] = torch.tensor(0.0)

        if 'attentions' in student_outputs and 'attentions' in teacher_outputs:
            attention_loss = self.attention_distillation(
                student_outputs['attentions'],
                teacher_outputs['attentions']
            )
            losses['attention'] = attention_loss
        else:
            attention_loss = 0
            losses['attention'] = torch.tensor(0.0)

        if not isinstance(feature_loss, torch.Tensor):
            feature_loss = torch.tensor(feature_loss, device=logits_loss.device, dtype=logits_loss.dtype)
        if not isinstance(attention_loss, torch.Tensor):
            attention_loss = torch.tensor(attention_loss, device=logits_loss.device, dtype=logits_loss.dtype)

        total_loss = (
                self.weights['logits'] * logits_loss +
                self.weights['feature'] * feature_loss +
                self.weights['attention'] * attention_loss +
                (1 - sum(self.weights.values())) * hard_loss
        )
        losses['total'] = total_loss

        return losses


class UNIDistillationTrainer:
    """UNI知识蒸馏训练器"""

    def __init__(self, teacher_model: nn.Module, student_model: nn.Module,
                 config: Dict, device: torch.device):
        self.teacher = teacher_model
        self.student = student_model
        self.config = config
        self.device = device

        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        self.distill_loss = UNIDistillationLoss(config)
        self.use_amp = False

    def get_warmup_lr(self, step: int, warmup_steps: int, base_lr: float) -> float:
        """计算warmup学习率"""
        if step < warmup_steps:
            return base_lr * step / warmup_steps
        return base_lr

    def train_epoch(self, train_loader: DataLoader, optimizer: optim.Optimizer,
                    epoch: int, global_step: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.student.train()

        total_loss = 0.0
        total_logits_loss = 0.0
        total_feature_loss = 0.0
        total_attention_loss = 0.0
        num_batches = 0

        warmup_steps = self.config["distillation"]["warmup_steps"]
        base_lr = self.config["distillation"]["lr"]

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            current_lr = self.get_warmup_lr(global_step, warmup_steps, base_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            with torch.no_grad():
                teacher_outputs = self.teacher(inputs)

            student_outputs = self.student(inputs)
            losses = self.distill_loss(student_outputs, teacher_outputs, targets)
            loss = losses['total']

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n⚠️ 检测到无效loss: {loss.item()}")
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(),
                                           self.config["training"]["gradient_clip"])
            optimizer.step()

            if not torch.isnan(loss) and not torch.isinf(loss):
                total_loss += loss.item()
                total_logits_loss += losses['logits'].item()
                total_feature_loss += losses['feature'].item() if isinstance(losses['feature'], torch.Tensor) else \
                losses['feature']
                total_attention_loss += losses['attention'].item() if isinstance(losses['attention'], torch.Tensor) else \
                losses['attention']
                num_batches += 1
            global_step += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}' if not torch.isnan(loss) else 'nan',
                'lr': f'{current_lr:.2e}'
            })

        return {
            'total_loss': total_loss / num_batches,
            'logits_loss': total_logits_loss / num_batches,
            'feature_loss': total_feature_loss / num_batches,
            'attention_loss': total_attention_loss / num_batches,
            'global_step': global_step
        }

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> nn.Module:
        """执行完整的蒸馏训练"""
        print("\n" + "=" * 80)
        print("📍 Step2: 知识蒸馏")
        print("=" * 80)

        optimizer = optim.AdamW(
            self.student.parameters(),
            lr=self.config["distillation"]["lr"],
            weight_decay=self.config["distillation"]["weight_decay"]
        )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config["distillation"]["epochs"]
        )

        best_acc = 0.0
        best_state = None
        global_step = 0

        # 🔴 关键改动：早停从20改为5
        patience = self.config["training"].get("patience", 5)
        min_delta = self.config["training"].get("min_delta", 0.001)
        epochs_no_improve = 0
        early_stop = False

        for epoch in range(self.config["distillation"]["epochs"]):
            if early_stop:
                print(f"\n⏹️ 早停触发！在epoch {epoch}停止训练 (连续{patience}个epoch未改进)")
                break

            train_stats = self.train_epoch(train_loader, optimizer, epoch, global_step)
            global_step = train_stats['global_step']

            val_acc = self.evaluate(val_loader)

            print(f"\n  Epoch {epoch + 1}/{self.config['distillation']['epochs']}:")
            print(f"    Train Loss: {train_stats['total_loss']:.4f}")
            print(f"    Val Acc: {val_acc:.2f}%")

            if val_acc > best_acc + min_delta:
                best_acc = val_acc
                best_state = copy.deepcopy(self.student.state_dict())
                epochs_no_improve = 0
                print(f"    🎯 新最佳准确率: {best_acc:.2f}%")
            else:
                epochs_no_improve += 1
                print(f"    ⏳ 验证准确率未提升 ({epochs_no_improve}/{patience})")

                if epochs_no_improve >= patience:
                    early_stop = True

            scheduler.step()

        if best_state is not None:
            self.student.load_state_dict(best_state)

        print(f"\n✅ 蒸馏完成，最佳准确率: {best_acc:.2f}%")

        return self.student

    def evaluate(self, dataloader: DataLoader) -> float:
        """评估模型"""
        self.student.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.student(inputs)
                _, predicted = outputs['fusion'].max(1)

                correct += (predicted == targets).sum().item()
                total += targets.size(0)

        return 100.0 * correct / total


# =============================================================================
# 第五部分: 数据加载与工具函数
# =============================================================================

class WSIDataset(Dataset):
    """病理图像数据集"""

    def __init__(self, patches, labels, transform=None):
        self.patches = patches
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch_info = self.patches[idx]
        label = self.labels[idx]

        try:
            if isinstance(patch_info, dict):
                try:
                    import openslide
                    slide = openslide.OpenSlide(patch_info['wsi_path'])
                    patch = slide.read_region(
                        (patch_info['x'], patch_info['y']),
                        patch_info.get('level', 0),
                        (patch_info.get('size', 224), patch_info.get('size', 224))
                    )
                    patch = np.array(patch)[..., 0:3]
                    slide.close()
                except Exception as e:
                    patch = np.zeros((224, 224, 3), dtype=np.uint8)

            elif isinstance(patch_info, str):
                from PIL import Image
                patch = Image.open(patch_info).convert('RGB')
                patch = np.array(patch)

            elif isinstance(patch_info, np.ndarray):
                patch = patch_info

            elif isinstance(patch_info, torch.Tensor):
                patch = patch_info.cpu().numpy()

            else:
                patch = np.zeros((224, 224, 3), dtype=np.uint8)

            if isinstance(patch, np.ndarray):
                if patch.dtype == np.uint8:
                    patch = patch.astype(np.float32) / 255.0
                else:
                    patch = patch.astype(np.float32)
                    if patch.max() > 1:
                        patch = patch / 255.0

                if len(patch.shape) == 3 and patch.shape[-1] == 3:
                    patch = np.transpose(patch, (2, 0, 1))
                elif len(patch.shape) == 2:
                    patch = np.stack([patch] * 3, axis=0)

                patch = torch.from_numpy(patch).float()

            if isinstance(patch, torch.Tensor) and patch.shape[-2:] != (224, 224):
                patch = F.interpolate(
                    patch.unsqueeze(0),
                    size=(224, 224),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)

            if self.transform is not None:
                from PIL import Image
                if isinstance(patch, torch.Tensor):
                    patch = (patch.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    patch = Image.fromarray(patch)
                patch = self.transform(patch)

        except Exception as e:
            patch = torch.zeros(3, 224, 224, dtype=torch.float32)

        return patch, label


def load_data(config: Dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """加载数据集"""
    print("\n📦 加载数据集...")

    data_path = config.get("data_path", "")

    if not os.path.exists(data_path):
        print(f"⚠️ 数据文件不存在: {data_path}")
        print("   使用模拟数据进行演示...")

        num_train = 1000
        num_val = 200
        num_test = 200

        train_dataset = WSIDataset(
            np.random.randint(0, 255, (num_train, 224, 224, 3), dtype=np.uint8),
            np.random.randint(0, config["original"]["num_classes"], num_train)
        )
        val_dataset = WSIDataset(
            np.random.randint(0, 255, (num_val, 224, 224, 3), dtype=np.uint8),
            np.random.randint(0, config["original"]["num_classes"], num_val)
        )
        test_dataset = WSIDataset(
            np.random.randint(0, 255, (num_test, 224, 224, 3), dtype=np.uint8),
            np.random.randint(0, config["original"]["num_classes"], num_test)
        )
    else:
        import pickle
        with open(data_path, 'rb') as f:
            datasets = pickle.load(f)

        train_dataset = WSIDataset(datasets['train']['patches'], datasets['train']['labels'])
        val_dataset = WSIDataset(datasets['val']['patches'], datasets['val']['labels'])
        test_dataset = WSIDataset(datasets['test']['patches'], datasets['test']['labels'])

    eval_size = min(config["training"]["eval_samples"], len(val_dataset))
    val_indices = np.random.choice(len(val_dataset), eval_size, replace=False)
    val_subset = Subset(val_dataset, val_indices)

    num_workers = config["training"]["num_workers"]
    if device_type == 'npu':
        num_workers = 0
        print("   ℹ️ NPU环境: num_workers设置为0")

    loader_kwargs = {
        'batch_size': config["training"]["batch_size"],
        'num_workers': num_workers,
    }

    if device_type != 'npu' and num_workers > 0:
        loader_kwargs.update({
            'pin_memory': config["training"].get("pin_memory", True),
            'prefetch_factor': config["training"].get("prefetch_factor", 3),
            'persistent_workers': config["training"].get("persistent_workers", True),
        })

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader_subset = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    val_loader_full = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    print(f"✅ 训练集: {len(train_dataset)}")
    print(f"✅ 验证集: {len(val_dataset)} (蒸馏训练用子集: {eval_size})")
    print(f"✅ 测试集: {len(test_dataset)}")

    return train_loader, val_loader_subset, val_loader_full, test_loader


def load_model(config: Dict) -> nn.Module:
    """加载模型"""
    print("\n🧠 加载模型...")

    model = OptimizedPyramidModel(num_classes=config["original"]["num_classes"])

    model_path = config.get("model_path", "")
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')

        # 🔴 关键改动：处理来自train2.py的checkpoint格式
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                # 假设整个checkpoint就是state_dict
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=False)
        print(f"✅ 模型加载成功: {model_path}")
    else:
        print(f"⚠️ 模型文件不存在，使用随机初始化")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 模型参数量: {total_params:,}")

    return model


def evaluate_model(model: nn.Module, dataloader: DataLoader, desc: str = "评估") -> float:
    """评估模型"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(tqdm(dataloader, desc=desc)):
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            _, predicted = outputs['fusion'].max(1)

            correct += (predicted == targets).sum().item()
            total += targets.size(0)

            if device_type == 'npu' and batch_idx % 5 == 0:
                torch.npu.empty_cache()

    accuracy = 100.0 * correct / total
    print(f"  {desc}: {accuracy:.2f}%")

    if device_type == 'npu':
        torch.npu.empty_cache()

    return accuracy


# =============================================================================
# 第六部分: 主流程
# =============================================================================

def main(args: argparse.Namespace):
    """主流程"""
    print("\n" + "=" * 80)
    print("🚀 UNI专用剪枝+蒸馏Pipeline（精简版）")
    print("=" * 80)

    os.makedirs(UNI_CONFIG["output_dir"], exist_ok=True)

    train_loader, val_loader_subset, val_loader_full, test_loader = load_data(UNI_CONFIG)
    model = load_model(UNI_CONFIG)

    print("\n📊 评估原始模型（完整验证集）...")
    original_val_acc = evaluate_model(model, val_loader_full, "原始模型-验证集")
    print("\n📊 评估原始模型（完整测试集）...")
    original_test_acc = evaluate_model(model, test_loader, "原始模型-测试集")

    teacher_model = OptimizedPyramidModel(num_classes=UNI_CONFIG["original"]["num_classes"])
    teacher_model.load_state_dict(model.state_dict())
    teacher_model = teacher_model.to(device)
    teacher_model.eval()

    # =========================================================================
    # Step1: 结构化剪枝
    # =========================================================================
    if args.stage in ['all', 'prune']:
        use_hard_pruning = UNI_CONFIG["pruning"].get("hard_pruning", False)

        if use_hard_pruning:
            print("\n🔪 使用硬剪枝模式（实际删除权重和层）...")
            hard_pruner = UNIHardPruner(model, UNI_CONFIG)
            pruning_records = hard_pruner.hard_prune_model()
            model = hard_pruner.get_pruned_model()

            if device_type == 'npu':
                torch.npu.empty_cache()
        else:
            print("\n⚠️ 软剪枝模式已移除，请使用硬剪枝")
            return

        pruned_val_acc = evaluate_model(model, val_loader_full, "剪枝后模型-验证集")

        torch.save({
            'model_state_dict': model.state_dict(),
            'pruning_records': pruning_records,
            'original_val_acc': original_val_acc,
            'original_test_acc': original_test_acc,
            'pruned_val_acc': pruned_val_acc,
            'hard_pruning': use_hard_pruning,
        }, os.path.join(UNI_CONFIG["output_dir"], "pruned_model.pth"))

        print(f"\n📊 剪枝效果:")
        print(f"   剪枝模式: 硬剪枝")
        print(f"   原始验证集准确率: {original_val_acc:.2f}%")
        print(f"   剪枝后验证集准确率: {pruned_val_acc:.2f}%")
        print(f"   准确率下降: {original_val_acc - pruned_val_acc:.2f}%")

        if use_hard_pruning:
            print(f"   参数减少: {pruning_records.get('params_before', 0) - pruning_records.get('params_after', 0):,}")

        if device_type == 'npu':
            torch.npu.empty_cache()

    # =========================================================================
    # Step2: 知识蒸馏
    # =========================================================================
    if args.stage in ['all', 'distill']:
        if args.stage == 'distill':
            checkpoint = torch.load(os.path.join(UNI_CONFIG["output_dir"], "pruned_model.pth"))
            model.load_state_dict(checkpoint['model_state_dict'])

        trainer = UNIDistillationTrainer(teacher_model, model, UNI_CONFIG, device)
        model = trainer.train(train_loader, val_loader_subset)

        distilled_val_acc = evaluate_model(model, val_loader_full, "蒸馏后模型-验证集")
        distilled_test_acc = evaluate_model(model, test_loader, "蒸馏后模型-测试集")

        print("\n💾 保存模型...")
        
        # 🔴 使用PatchedAttention类后，模型可以正常pickle
        # 保存完整的模型对象（包含剪枝后的结构）
        save_dict = {
            'model': model.cpu(),  # 🔴 关键：保存完整的模型对象
            'original_val_acc': original_val_acc,
            'original_test_acc': original_test_acc,
            'distilled_val_acc': distilled_val_acc,
            'distilled_test_acc': distilled_test_acc,
            'config': UNI_CONFIG,
            'pruning_info': {
                'heads_pruned': UNI_CONFIG['pruning']['head_pruning']['heads_to_prune_per_layer'],
                'ffn_keep_ratio': UNI_CONFIG['pruning']['ffn_pruning']['keep_ratio_by_layer_group'],
                'layers_removed': UNI_CONFIG['pruning']['layer_pruning']['layers_to_remove'],
            }
        }
        torch.save(save_dict, os.path.join(UNI_CONFIG["output_dir"], "distilled_model.pth"))

        print(f"\n📊 蒸馏效果:")
        print(f"   原始验证集准确率: {original_val_acc:.2f}%")
        print(f"   蒸馏后验证集准确率: {distilled_val_acc:.2f}%")
        print(f"   原始测试集准确率: {original_test_acc:.2f}%")
        print(f"   蒸馏后测试集准确率: {distilled_test_acc:.2f}%")
        print(f"   ✅ 模型已保存到: {os.path.join(UNI_CONFIG['output_dir'], 'distilled_model.pth')}")

    # =========================================================================
    # 最终总结
    # =========================================================================
    print("\n" + "=" * 80)
    print("🎉 Pipeline完成！")
    print("=" * 80)

    print(f"\n📊 最终结果总结:")
    print(f"   原始模型 - 验证集: {original_val_acc:.2f}%")
    print(f"   原始模型 - 测试集: {original_test_acc:.2f}%")

    if args.stage in ['all', 'prune']:
        print(f"   剪枝后 - 验证集: {pruned_val_acc:.2f}%")

    if args.stage in ['all', 'distill']:
        print(f"   蒸馏后 - 验证集: {distilled_val_acc:.2f}%")
        print(f"   蒸馏后 - 测试集: {distilled_test_acc:.2f}%")
        print(f"\n   📈 测试集准确率变化: {distilled_test_acc - original_test_acc:+.2f}%")

    print(f"\n📁 结果保存到: {UNI_CONFIG['output_dir']}")


def run_tests():
    """运行测试"""
    print("\n" + "=" * 80)
    print("🧪 运行组件测试")
    print("=" * 80)

    print("\n测试1: 模型创建")
    model = OptimizedPyramidModel(num_classes=4).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ 模型创建成功，参数量: {total_params:,}")

    print("\n测试2: 前向传播")
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        outputs = model(dummy_input)
    print(f"✅ 前向传播成功，输出keys: {list(outputs.keys())}")

    print("\n测试3: 硬剪枝器")
    hard_pruner = UNIHardPruner(model, UNI_CONFIG)
    records = hard_pruner.hard_prune_model()
    print(f"✅ 硬剪枝完成")

    print("\n测试4: 蒸馏损失")
    distill_loss = UNIDistillationLoss(UNI_CONFIG)
    teacher_logits = torch.randn(2, 4).to(device)
    student_logits = torch.randn(2, 4).to(device)
    targets = torch.tensor([0, 1]).to(device)

    losses = distill_loss(
        {'fusion': student_logits, 'features': {}, 'attentions': []},
        {'fusion': teacher_logits, 'features': {}, 'attentions': []},
        targets
    )
    print(f"✅ 蒸馏损失计算成功")
    print(f"   总损失: {losses['total'].item():.4f}")
    print(f"   Logits损失: {losses['logits'].item():.4f}")

    print("\n" + "=" * 80)
    print("🎉 所有测试通过！")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='UNI专用剪枝+蒸馏Pipeline（精简版）')
    parser.add_argument('--stage', type=str, default='all',
                        choices=['all', 'prune', 'distill'],
                        help='运行阶段: all/prune/distill')
    parser.add_argument('--test', action='store_true',
                        help='运行测试模式')

    args, unknown = parser.parse_known_args()

    if args.test:
        run_tests()
    else:
        main(args)