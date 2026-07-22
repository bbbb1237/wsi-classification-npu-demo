#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
蒸馏后UNI模型 - ONNX导出 + OM转换 (batch_size=128)
================================================================================
功能：
  1. 加载剪枝蒸馏后的PyTorch模型
  2. 导出ONNX模型（支持动态Batch）
  3. 转换为Ascend910B4兼容的OM模型（batch_size=128）

芯片：Ascend910B4
支持Batch Size：1, 2, 4, 8, 16, 32, 64, 128
================================================================================
"""

import os
import sys
import warnings
import argparse
import subprocess
import time
import json

warnings.filterwarnings('ignore')

# 环境变量配置
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
import pickle
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from tqdm import tqdm

print("=" * 80)
print("蒸馏后UNI模型 - ONNX导出 + OM转换 + 精度验证")
print("=" * 80)

# =============================================================================
# 配置
# =============================================================================

CONFIG = {
    "model_path": "/home/ma-user/work/distilled_model.pth",
    "data_path": "/home/ma-user/work/patches_v2/final_datasets_v2.pkl",
    "output_dir": "/home/ma-user/work/distilled_om_output",
    "soc_version": "Ascend910B4",
    "batch_sizes": [1, 2, 4, 8, 16, 32, 64, 128],
    "num_classes": 4,
    "val_samples": 500,  # 验证样本数
}


# =============================================================================
# 可pickle的Attention类
# =============================================================================

class PatchedAttention(nn.Module):
    """可pickle的Attention类 - 用于加载剪枝后的模型"""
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


# =============================================================================
# 模型定义
# =============================================================================

class PyramidFeatureExtractor(nn.Module):
    """金字塔特征提取器"""
    def __init__(self, backbone, layer_indices=[5, 8, 16]):
        super().__init__()
        self.backbone = backbone
        self.layer_indices = layer_indices
        self.features = {}
        self.hooks = []
        for idx in layer_indices:
            if idx < len(self.backbone.blocks):
                hook = self.backbone.blocks[idx].register_forward_hook(FeatureHook(self, idx))
                self.hooks.append(hook)

    def forward(self, x):
        self.features = {}
        _ = self.backbone(x)
        layer_features = []
        for idx in self.layer_indices:
            if idx in self.features:
                feat = self.features[idx]
                pooled_feat = feat.mean(dim=1)
                layer_features.append(pooled_feat)

        # 如果没有提取到足够的特征，使用最后一个特征
        while len(layer_features) < 3:
            if layer_features:
                layer_features.append(layer_features[-1])
            else:
                layer_features.append(torch.zeros(x.size(0), 1024))

        layer_features = layer_features[:3]
        fused_feat = torch.cat(layer_features, dim=1)
        return {
            'shallow': layer_features[0],
            'middle': layer_features[1],
            'deep': layer_features[2],
            'fused': fused_feat
        }


class OptimizedPyramidModel(nn.Module):
    """蒸馏后的UNI模型 - 保持类名与保存时一致"""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = timm.create_model(
            'vit_large_patch16_224', pretrained=False,
            init_values=1e-5, num_classes=0,
            dynamic_img_size=True
        )
        self.feature_extractor = PyramidFeatureExtractor(
            self.backbone, [5, 8, 16]
        )

        # 分类器定义
        self.shallow_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(1024, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
        )
        self.middle_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(1024, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
        )
        self.deep_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(1024, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, num_classes)
        )
        self.pyramid_fusion_classifier = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(3072, 256),
            nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        return {
            'shallow': self.shallow_classifier(features['shallow']),
            'middle': self.middle_classifier(features['middle']),
            'deep': self.deep_classifier(features['deep']),
            'fusion': self.pyramid_fusion_classifier(features['fused'])
        }


# =============================================================================
# 简化的ONNX导出模型
# =============================================================================

class SimpleONNXModel(nn.Module):
    """用于ONNX导出的简化模型"""
    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model

    def forward(self, x):
        outputs = self.original_model(x)
        return outputs['fusion']


# =============================================================================
# 模型加载
# =============================================================================

def load_distilled_model(model_path):
    """加载蒸馏后的模型"""
    print(f"\n{'=' * 60}")
    print("加载蒸馏后模型")
    print(f"{'=' * 60}")
    print(f"路径: {model_path}")

    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在")
        return None, None, None

    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        if 'model' in checkpoint:
            print("✅ 检测到完整模型对象，直接加载")
            model = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            print("✅ 检测到模型state_dict，创建模型并加载权重")
            model = OptimizedPyramidModel(num_classes=CONFIG['num_classes'])
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            print("✅ 检测到纯state_dict，创建模型并加载权重")
            model = OptimizedPyramidModel(num_classes=CONFIG['num_classes'])
            model.load_state_dict(checkpoint, strict=False)

        model.eval()
        print(f"✅ 模型加载成功! 参数量: {sum(p.numel() for p in model.parameters()):,}")

        original_acc = checkpoint.get('distilled_val_acc', checkpoint.get('distilled_test_acc',
                        checkpoint.get('val_acc', checkpoint.get('best_acc', 0))))
        if original_acc:
            print(f"蒸馏后精度: {original_acc:.2f}%")

        return model, original_acc, checkpoint

    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


# =============================================================================
# ONNX导出
# =============================================================================

def export_onnx(model, output_path):
    """导出ONNX模型（支持动态Batch）"""
    print(f"\n{'=' * 60}")
    print("导出ONNX模型")
    print(f"{'=' * 60}")

    model.eval().cpu()

    # 创建简化的导出模型
    onnx_model = SimpleONNXModel(model)
    onnx_model.eval()

    # 动态batch配置
    dynamic_axes = {
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }

    try:
        torch.onnx.export(
            onnx_model,
            torch.randn(1, 3, 224, 224),
            output_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
        )

        # 验证ONNX
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        # 打印输入信息
        inp = onnx_model.graph.input[0]
        dims = []
        for dim in inp.type.tensor_type.shape.dim:
            if dim.dim_param:
                dims.append(dim.dim_param)
            else:
                dims.append(str(dim.dim_value))

        size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"\n✅ ONNX导出成功")
        print(f"   路径: {output_path}")
        print(f"   大小: {size_mb:.2f} MB")
        print(f"   输入Shape: [{', '.join(dims)}]")
        print(f"   动态Batch: 支持")

        return True

    except Exception as e:
        print(f"\n❌ ONNX导出失败: {e}")
        import traceback
        traceback.print_exc()
        return False


# =============================================================================
# OM转换
# =============================================================================

def find_atc():
    """查找ATC工具"""
    atc_paths = [
        'atc',
        '/usr/local/Ascend/ascend-toolkit/latest/bin/atc',
        '/usr/local/Ascend/ascend-toolkit/latest/atc/bin/atc',
        '/home/ma-user/Ascend/ascend-toolkit/latest/bin/atc',
        '/usr/local/Ascend/ascend-toolkit/latest/tools/atc/bin/atc',
    ]

    for path in atc_paths:
        if os.path.exists(path):
            return path
        try:
            result = subprocess.run(['which', path], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                return path
        except:
            pass

    return None


def run_atc(onnx_path, om_output, batch_size, device_id, precision_mode='force_fp16'):
    """执行ATC转换"""
    atc = find_atc()
    if not atc:
        return False, "未找到ATC工具，请检查Ascend Toolkit是否安装"

    input_shape = f"input:{batch_size},3,224,224"

    cmd = [
        atc,
        '--model', onnx_path,
        '--framework', '5',
        '--output', om_output,
        '--input_shape', input_shape,
        '--soc_version', CONFIG['soc_version'],
        '--output_type', 'FP32',
        '--precision_mode', precision_mode,  # FP16精度
        '--enable_small_channel', '1'  # 启用小通道优化，使用1而不是16
    ]

    print(f"\n   执行命令:")
    print(f"   {' '.join(cmd)}")

    env = os.environ.copy()
    env['ASCEND_DEVICE_ID'] = str(device_id)

    try:
        # 执行ATC，实时输出日志
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env
        )

        output_lines = []
        while True:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                output_lines.append(line)
                print(f"   [ATC] {line.rstrip()}")

        om_path = om_output + '.om'
        if process.returncode == 0 and os.path.exists(om_path):
            return True, om_path
        else:
            error_output = ''.join(output_lines[-50:])  # 最后50行
            return False, f"ATC返回码: {process.returncode}\n{error_output}"

    except subprocess.TimeoutExpired:
        return False, "ATC转换超时"
    except Exception as e:
        return False, f"执行异常: {e}"


def convert_to_om(onnx_path, output_dir, batch_sizes, device_id):
    """转换为多Batch OM模型"""
    print(f"\n{'=' * 60}")
    print("ONNX → OM 转换")
    print(f"{'=' * 60}")
    print(f"   输入ONNX: {onnx_path}")
    print(f"   目标芯片: {CONFIG['soc_version']}")
    print(f"   设备ID: {device_id}")
    print(f"   Batch Sizes: {batch_sizes}")
    print(f"   精度模式: FP16")

    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.basename(onnx_path).replace('.onnx', '')
    success_list = []

    for bs in batch_sizes:
        print(f"\n{'─' * 50}")
        print(f"转换 batch_size={bs}")
        print(f"{'─' * 50}")

        om_output = os.path.join(output_dir, f"{base_name}_bs{bs}")
        om_path = om_output + '.om'

        # 如果已存在，跳过
        if os.path.exists(om_path):
            size_mb = os.path.getsize(om_path) / 1024 / 1024
            print(f"   ✅ 已存在: {om_path} ({size_mb:.2f} MB)")
            success_list.append({'batch_size': bs, 'path': om_path, 'size_mb': size_mb})
            continue

        success, result = run_atc(onnx_path, om_output, bs, device_id)

        if success:
            size_mb = os.path.getsize(result) / 1024 / 1024
            print(f"\n   ✅ 成功: {result}")
            print(f"   大小: {size_mb:.2f} MB")
            success_list.append({'batch_size': bs, 'path': result, 'size_mb': size_mb})
        else:
            print(f"\n   ❌ 失败:")
            print(f"   {result}")

    return success_list


# =============================================================================
# 数据集
# =============================================================================

class BreastCancerDataset(Dataset):
    """乳腺癌数据集"""
    def __init__(self, patches, labels, transform=None):
        self.patches = patches
        self.labels = labels
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = self.patches[idx]
        label = self.labels[idx]

        try:
            if isinstance(patch, dict):
                try:
                    import openslide
                    slide = openslide.OpenSlide(patch['wsi_path'])
                    img = slide.read_region(
                        (patch['x'], patch['y']),
                        patch.get('level', 0),
                        (patch.get('size', 224), patch.get('size', 224))
                    )
                    img = np.array(img)[..., 0:3]
                    slide.close()
                except Exception as e:
                    img = np.zeros((224, 224, 3), dtype=np.uint8)
            elif isinstance(patch, str):
                img = Image.open(patch).convert('RGB')
                img = np.array(img)
            elif isinstance(patch, np.ndarray):
                img = patch
            else:
                img = np.zeros((224, 224, 3), dtype=np.uint8)

            if isinstance(img, np.ndarray):
                if img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                else:
                    img = img.astype(np.float32)
                    if img.max() > 1:
                        img = img / 255.0

                if len(img.shape) == 3 and img.shape[-1] == 3:
                    img = np.transpose(img, (2, 0, 1))
                elif len(img.shape) == 2:
                    img = np.stack([img] * 3, axis=0)

                img = torch.from_numpy(img).float()

            if isinstance(img, torch.Tensor) and img.shape[-2:] != (224, 224):
                img = torch.nn.functional.interpolate(
                    img.unsqueeze(0),
                    size=(224, 224),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)

            if self.transform:
                from PIL import Image
                if isinstance(img, torch.Tensor):
                    img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    img = Image.fromarray(img)
                img = self.transform(img)

            return img, label
        except Exception as e:
            return torch.zeros(3, 224, 224), label


# =============================================================================
# OM推理验证
# =============================================================================

def evaluate_om_model(om_path, test_loader, device_id=0):
    """使用OM模型进行推理验证"""
    print(f"\n{'=' * 60}")
    print(f"OM模型推理验证")
    print(f"{'=' * 60}")
    print(f"   OM模型: {om_path}")
    print(f"   设备ID: {device_id}")

    if not os.path.exists(om_path):
        print(f"❌ OM模型不存在: {om_path}")
        return None

    # 设置环境变量
    os.environ['ASCEND_DEVICE_ID'] = str(device_id)
    os.environ['ASCEND_AICORE_NUM'] = '32'
    os.environ['ASCEND_CUBE_POLICY'] = '2'

    # 方式1: 使用ais_bench
    try:
        from ais_bench.infer.interface import InferSession

        print(f"\n[方式1] 使用 ais_bench.infer.interface.InferSession")
        size_mb = os.path.getsize(om_path) / 1024 / 1024
        print(f"   模型大小: {size_mb:.2f} MB")

        session = InferSession(device_id=device_id, model_path=om_path)
        print(f"✅ OM模型加载成功")

        correct, total = 0, 0
        start_time = time.time()

        for batch_idx, (inputs, targets) in enumerate(tqdm(test_loader, desc="OM推理")):
            inputs_np = inputs.numpy().astype(np.float32)
            targets_np = targets.numpy()
            batch_size = inputs_np.shape[0]

            # 检查输入形状
            if inputs_np.shape != (batch_size, 3, 224, 224):
                print(f"\n  ⚠️ 批次 {batch_idx} 输入形状异常: {inputs_np.shape}")
                continue

            # 检查输入数据范围（第一个批次）
            if batch_idx == 0:
                print(f"\n  数据范围检查:")
                print(f"    最小值: {inputs_np.min():.4f}")
                print(f"    最大值: {inputs_np.max():.4f}")
                print(f"    均值: {inputs_np.mean():.4f}")
                print(f"    标准差: {inputs_np.std():.4f}")

            # 直接批量推理（使用实际的batch_size）
            try:
                outputs = session.infer([inputs_np])
                logits = outputs[-1] if len(outputs) > 1 else outputs[0]

                if logits.shape[1] > 4:
                    logits = logits[:, :4]

                pred = np.argmax(logits, axis=1)
                correct += (pred == targets_np).sum()
                total += batch_size

            except Exception as e:
                print(f"\n  ❌ 批次 {batch_idx} 推理失败: {e}")
                import traceback
                traceback.print_exc()
                total += batch_size

        elapsed = time.time() - start_time
        accuracy = 100.0 * correct / total if total > 0 else 0

        print(f"\n✅ OM推理完成")
        print(f"   精度: {accuracy:.2f}%")
        print(f"   样本数: {total}")
        print(f"   速度: {total / elapsed:.2f} samples/s")
        print(f"   平均耗时: {elapsed / total * 1000:.2f} ms/sample")

        return accuracy

    except ImportError as e:
        print(f"⚠️ ais_bench未安装: {e}")
        print("   请运行: pip install ais-bench")
    except Exception as e:
        print(f"⚠️ ais_bench方式失败: {e}")
        import traceback
        traceback.print_exc()

    # 方式2: 使用aclruntime
    try:
        import aclruntime

        print(f"\n[方式2] 使用 aclruntime")

        opts = aclruntime.session_options()
        session = aclruntime.InferenceSession(om_path, 0, opts)

        print(f"✅ OM模型加载成功")

        input_info = session.get_inputs()[0]
        output_info = session.get_outputs()[0]

        print(f"   输入: {input_info.name}, shape={input_info.shape}")
        print(f"   输出: {output_info.name}, shape={output_info.shape}")

        correct, total = 0, 0
        start_time = time.time()

        for inputs, targets in tqdm(test_loader, desc="OM推理"):
            inputs_np = inputs.numpy().astype(np.float32)
            targets_np = targets.numpy()
            batch_size = inputs_np.shape[0]

            for i in range(batch_size):
                try:
                    single_input = inputs_np[i:i + 1]

                    # 尝试多种 tensor 创建方式
                    try:
                        input_tensor = aclruntime.create_tensor_from_numpy(single_input)
                    except (AttributeError, TypeError):
                        try:
                            input_tensor = aclruntime.Tensor()
                            input_tensor.from_numpy(single_input)
                        except (TypeError, AttributeError):
                            input_tensor = single_input

                    # 执行推理
                    if isinstance(input_tensor, np.ndarray):
                        outputs = session.run(None, {input_info.name: input_tensor})
                    else:
                        outputs = session.run([input_tensor])

                    # 获取预测结果
                    if isinstance(outputs, list):
                        logits = outputs[0].to_numpy() if hasattr(outputs[0], 'to_numpy') else outputs[0]
                    else:
                        logits = outputs

                    if logits.shape[1] > 4:
                        logits = logits[:, :4]

                    pred = np.argmax(logits, axis=1)[0]
                    correct += (pred == targets_np[i])
                    total += 1

                except Exception as e:
                    print(f"\n  样本 {i} 推理失败: {e}")
                    total += 1

        elapsed = time.time() - start_time
        accuracy = 100.0 * correct / total if total > 0 else 0

        print(f"\n✅ OM推理完成")
        print(f"   精度: {accuracy:.2f}%")
        print(f"   样本数: {total}")
        print(f"   速度: {total / elapsed:.2f} samples/s")
        print(f"   平均耗时: {elapsed / total * 1000:.2f} ms/sample")

        return accuracy

    except ImportError:
        print("⚠️ aclruntime未安装")
    except Exception as e:
        print(f"⚠️ aclruntime方式失败: {e}")
        import traceback
        traceback.print_exc()

    return None


# =============================================================================
# 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='蒸馏模型→OM转换 + 精度验证 (Ascend910B4)')
    parser.add_argument('--model_path', type=str, default=CONFIG['model_path'])
    parser.add_argument('--output_dir', type=str, default=CONFIG['output_dir'])
    parser.add_argument('--batch_sizes', type=str, default='1,2,4,8,16,32,64,128')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--onnx_path', type=str, default=None, help='直接使用现有ONNX模型')
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp16', 'fp32'],
                       help='精度模式 (fp16或fp32)')
    parser.add_argument('--skip_validation', action='store_true', help='跳过OM模型精度验证')
    parser.add_argument('--val_samples', type=int, default=CONFIG['val_samples'], help='验证样本数')

    # 解析参数，忽略Jupyter添加的额外参数
    args, unknown = parser.parse_known_args()

    # 解析batch sizes
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(',')]

    # 设置精度模式
    precision_mode = 'force_fp16' if args.precision == 'fp16' else 'force_fp32'

    print(f"\n{'=' * 60}")
    print("配置")
    print(f"{'=' * 60}")
    print(f"  芯片: {CONFIG['soc_version']}")
    print(f"  模型: {args.model_path}")
    print(f"  数据: {CONFIG['data_path']}")
    print(f"  输出: {args.output_dir}")
    print(f"  Batch Sizes: {batch_sizes}")
    print(f"  精度: {args.precision.upper()}")
    print(f"  验证样本数: {args.val_samples}")

    # 选择设备
    device_id = args.device_id if args.device_id is not None else 0
    print(f"  设备ID: {device_id}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. ONNX模型
    if args.onnx_path and os.path.exists(args.onnx_path):
        onnx_path = args.onnx_path
        print(f"\n✅ 使用现有ONNX: {onnx_path}")
    else:
        # 加载模型
        model, original_acc, checkpoint = load_distilled_model(args.model_path)

        if model is None:
            print("\n❌ 模型加载失败，退出")
            return 1

        # 导出ONNX
        onnx_path = os.path.join(args.output_dir, 'distilled_model.onnx')
        if not export_onnx(model, onnx_path):
            print("\n❌ ONNX导出失败，退出")
            return 1

    # 2. 转换OM
    success_models = convert_to_om(onnx_path, args.output_dir, batch_sizes, device_id)

    if not success_models:
        print(f"\n{'=' * 60}")
        print("❌ 所有OM转换失败")
        print(f"{'=' * 60}")
        print("\n可能原因:")
        print("  1. ATC工具未正确安装")
        print("  2. ONNX模型格式不兼容")
        print("  3. NPU设备内存不足")
        print("\n排查方法:")
        print("  1. 检查ATC: atc --help")
        print("  2. 检查NPU: npu-smi info")
        print("  3. 检查ONNX: python -c \"import onnx; onnx.checker.check_model(onnx.load('distilled_model.onnx'))\"")
        return 1

    # 3. OM模型精度验证
    om_accuracy = None
    if not args.skip_validation:
        print(f"\n{'=' * 80}")
        print("OM模型精度验证")
        print(f"{'=' * 80}")

        # 加载测试集
        if not os.path.exists(CONFIG['data_path']):
            print(f"❌ 数据文件不存在: {CONFIG['data_path']}")
        else:
            with open(CONFIG['data_path'], 'rb') as f:
                datasets = pickle.load(f)

            test_patches = datasets['test']['patches']
            test_labels = datasets['test']['labels']

            # 采样验证数据
            import random
            random.seed(42)
            val_indices = random.sample(range(len(test_patches)), min(args.val_samples, len(test_patches)))
            val_patches = [test_patches[i] for i in val_indices]
            val_labels = [test_labels[i] for i in val_indices]

            # 确保验证样本数是128的倍数，避免最后一个批次不完整
            val_samples_aligned = (len(val_patches) // 128) * 128
            val_patches_aligned = val_patches[:val_samples_aligned]
            val_labels_aligned = val_labels[:val_samples_aligned]

            test_dataset = BreastCancerDataset(val_patches_aligned, val_labels_aligned)
            # 使用batch_size=128匹配OM模型
            test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

            print(f"   测试集样本数: {len(test_patches)}")
            print(f"   验证样本数: {len(val_patches_aligned)} (对齐到128的倍数)")

            # 使用batch_size=128的OM模型进行验证
            bs128_model = [m for m in success_models if m['batch_size'] == 128]
            if bs128_model:
                om_accuracy = evaluate_om_model(bs128_model[0]['path'], test_loader, device_id)
            else:
                print(f"⚠️ 未找到batch_size=128的OM模型")

    # 4. 输出总结
    print(f"\n{'=' * 80}")
    print("转换完成")
    print(f"{'=' * 80}")
    print(f"\n成功转换 {len(success_models)}/{len(batch_sizes)} 个OM模型:\n")
    print(f"{'Batch Size':<12} {'路径':<60} {'大小(MB)':<10}")
    print("-" * 82)

    for m in success_models:
        print(f"{m['batch_size']:<12} {m['path']:<60} {m['size_mb']:<10.2f}")

    # 保存记录
    record = {
        'soc_version': CONFIG['soc_version'],
        'precision': args.precision,
        'onnx_path': onnx_path,
        'models': success_models,
        'original_accuracy': float(original_acc) if original_acc else None,
        'om_accuracy': float(om_accuracy) if om_accuracy else None,
        'val_samples': args.val_samples,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    record_path = os.path.join(args.output_dir, 'conversion_record.json')
    with open(record_path, 'w') as f:
        json.dump(record, f, indent=2)

    print(f"\n记录已保存: {record_path}")

    # 计算模型大小
    if success_models:
        fp32_size = sum(p.numel() * 4 for p in model.parameters()) / (1024 ** 2) if model else 0
        fp16_size = fp32_size / 2

        print(f"\n{'=' * 80}")
        print("模型信息")
        print(f"{'=' * 80}")
        print(f"\nPyTorch模型:")
        print(f"  FP32: {fp32_size:.2f} MB")
        print(f"  FP16: {fp16_size:.2f} MB")
        print(f"  压缩率: 50%")

        print(f"\n原始精度: {original_acc:.2f}%")
        if om_accuracy is not None:
            print(f"OM推理精度: {om_accuracy:.2f}%")
            print(f"精度损失: {abs(original_acc - om_accuracy):.2f}%")

        print(f"\nOM模型 (batch_size=128):")
        bs128_model = [m for m in success_models if m['batch_size'] == 128]
        if bs128_model:
            print(f"  路径: {bs128_model[0]['path']}")
            print(f"  大小: {bs128_model[0]['size_mb']:.2f} MB")

    print(f"\n{'=' * 80}")
    print("使用方法")
    print(f"{'=' * 80}")
    print(f"\n# 使用batch_size=128的OM模型进行推理")
    print(f"python inference.py --model {success_models[-1]['path']} --batch_size 128")

    return 0


if __name__ == "__main__":
    sys.exit(main())
