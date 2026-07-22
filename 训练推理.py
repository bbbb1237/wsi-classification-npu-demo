#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BACH乳腺癌分类系统 - 推理性能与精度分析（模型结构严格匹配train2.py）
已修复所有参数维度，含全面性能/精度结果输出。
优化：添加四阶段延迟测量、百分位统计、标准差计算
修复：移除dataclass装饰器，使用传统类定义
"""

import torch
import torch.nn as nn
import os
import time
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import json
from tqdm import tqdm
import pickle
import warnings
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)
import seaborn as sns
from torchvision import transforms
from typing import Dict, List, Tuple

warnings.filterwarnings('ignore')

# ======== 设备检测 ========
def check_npu_available():
    try:
        import torch_npu
        torch.npu.set_compile_mode(jit_compile=False)
        return True
    except ImportError:
        return False

if check_npu_available():
    import torch_npu
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    device_type = "NPU"
else:
    device = torch.device("cpu")
    device_type = "CPU"

print(f"✅ 推理设备: {device_type}")
print("="*60)

# ======== 配置（与train2完全一致） ========
CONFIG = {
    "architecture": "vit_large_patch16_224",
    "patch_size": 64,
    "img_size": 224,
    "init_values": 1e-5,
    "num_features": 1024,
    "dynamic_img_size": False,
    "layer_indices": [8, 16, 23],
    "layer_weights": [0.2, 0.2, 0.3, 0.3],
    "fusion_dim": 3072,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


# ======== 延迟指标数据类（传统类定义，兼容性更好） ========
class LatencyMetrics:
    """延迟指标数据类 - 统计各阶段延迟"""

    def __init__(self):
        self.count = 0
        self.total_time_ms = 0.0
        self.min_ms = float('inf')
        self.max_ms = 0.0
        self.latencies_ms = []

    def add(self, latency_ms):
        """添加一个延迟样本"""
        self.count += 1
        self.total_time_ms += latency_ms
        self.min_ms = min(self.min_ms, latency_ms)
        self.max_ms = max(self.max_ms, latency_ms)
        self.latencies_ms.append(latency_ms)

    def get_avg_ms(self):
        """获取平均延迟"""
        return self.total_time_ms / max(1, self.count)

    def get_percentile(self, p):
        """获取指定百分位延迟"""
        if not self.latencies_ms:
            return 0.0
        return float(np.percentile(self.latencies_ms, p))

    def get_std_ms(self):
        """获取标准差"""
        if len(self.latencies_ms) < 2:
            return 0.0
        return float(np.std(self.latencies_ms))

    def to_dict(self):
        """转换为字典"""
        return {
            'count': self.count,
            'avg_ms': round(self.get_avg_ms(), 3),
            'min_ms': round(self.min_ms, 3) if self.min_ms != float('inf') else 0,
            'max_ms': round(self.max_ms, 3),
            'std_ms': round(self.get_std_ms(), 3),
            'p50_ms': round(self.get_percentile(50), 3),
            'p90_ms': round(self.get_percentile(90), 3),
            'p95_ms': round(self.get_percentile(95), 3),
            'p99_ms': round(self.get_percentile(99), 3),
            'qps': round(1000.0 / self.get_avg_ms(), 2) if self.get_avg_ms() > 0 else 0,
        }


# ======== 模型定义（头全部128，融合头256/128） ========
class PyramidFeatureExtractor(nn.Module):
    def __init__(self, backbone, layer_indices=[8,16,23]):
        super().__init__()
        self.backbone = backbone
        self.layer_indices = layer_indices
        self.features = {}
        self.hooks = []
        for idx in layer_indices:
            hook = self.backbone.blocks[idx].register_forward_hook(self._get_hook_fn(idx))
            self.hooks.append(hook)

    def _get_hook_fn(self, layer_idx):
        def hook_fn(module, input, output):
            self.features[layer_idx] = output
        return hook_fn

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
    def __init__(self, num_classes=4):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            CONFIG["architecture"],
            pretrained=False,
            init_values=CONFIG["init_values"],
            num_classes=0,
            dynamic_img_size=CONFIG["dynamic_img_size"]
        )
        self.feature_extractor = PyramidFeatureExtractor(self.backbone, CONFIG["layer_indices"])
        dropout = 0.35
        self.shallow_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CONFIG["num_features"], 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes)
        )
        self.middle_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CONFIG["num_features"], 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes)
        )
        self.deep_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CONFIG["num_features"], 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes)
        )
        self.pyramid_fusion_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CONFIG["fusion_dim"], 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        return {
            'shallow': self.shallow_classifier(features['shallow']),
            'middle': self.middle_classifier(features['middle']),
            'deep': self.deep_classifier(features['deep']),
            'fusion': self.pyramid_fusion_classifier(features['fused'])
        }


# ======== 推理基准类（优化版：四阶段延迟测量） ========
class InferenceBenchmark:
    def __init__(self, model_path, data_path, device):
        self.model_path = model_path
        self.data_path = data_path
        self.device = device
        self.model = None
        self.class_names = ['Normal', 'Benign', 'InSitu', 'Invasive']
        self.results = {}

        # 四阶段延迟统计
        self.stage_metrics = {
            'preprocess': LatencyMetrics(),
            'inference': LatencyMetrics(),
            'postprocess': LatencyMetrics(),
            'end_to_end': LatencyMetrics(),
        }

    def load_model(self):
        print("\n📦 加载模型...")
        if not os.path.exists(self.model_path):
            print(f"❌ 模型文件不存在: {self.model_path}")
            return False
        try:
            checkpoint = torch.load(self.model_path, map_location='cpu')
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            self.model = OptimizedPyramidModel(num_classes=4)
            self.model.load_state_dict(state_dict, strict=False)
            self.model = self.model.to(self.device)
            self.model.eval()
            model_size = os.path.getsize(self.model_path) / (1024**2)
            self.model_size_mb = model_size
            print(f"✅ 模型加载成功，文件大小: {model_size:.2f}MB")
            return True
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def load_data(self):
        print("\n📦 加载测试数据...")
        if not os.path.exists(self.data_path):
            print(f"❌ 数据文件不存在: {self.data_path}")
            return None, None
        try:
            with open(self.data_path, 'rb') as f:
                datasets = pickle.load(f)
            test_patches = datasets['test']['patches']
            test_labels = datasets['test']['labels']
            print(f"✅ 数据加载成功，测试集总样本: {len(test_patches)}")
            return test_patches, test_labels
        except Exception as e:
            print(f"❌ 测试数据加载失败: {e}")
            return None, None

    def run_single_inference_with_timing(self, batch_tensor):
        """
        运行单次推理并测量各阶段延迟

        Returns:
            Tuple[logits, latencies_dict]
        """
        # 端到端计时开始
        t_end_to_end_start = time.perf_counter()

        # 预处理已在外部完成，这里只记录预处理时间（在外部测量）
        t_preprocess_start = time.perf_counter()
        # 预处理操作（如果需要）
        t_preprocess_end = time.perf_counter()

        # 推理
        t_inference_start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(batch_tensor)
        if device.type == "npu":
            torch.npu.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t_inference_end = time.perf_counter()

        # 后处理
        t_postprocess_start = time.perf_counter()
        logits = outputs['fusion']
        preds = logits.argmax(dim=1)
        t_postprocess_end = time.perf_counter()

        # 端到端计时结束
        t_end_to_end_end = time.perf_counter()

        # 计算延迟（毫秒）
        latencies = {
            'preprocess_ms': (t_preprocess_end - t_preprocess_start) * 1000,
            'inference_ms': (t_inference_end - t_inference_start) * 1000,
            'postprocess_ms': (t_postprocess_end - t_postprocess_start) * 1000,
            'end_to_end_ms': (t_end_to_end_end - t_end_to_end_start) * 1000,
        }

        return logits, latencies

    def benchmark_latency(self, batch_sizes=[1,2,4,8,16,32], num_iterations=100, warmup_iterations=10):
        """
        延迟测试（优化版：四阶段延迟测量 + 百分位统计）

        Args:
            batch_sizes: 批大小列表
            num_iterations: 每个批大小的测试迭代次数
            warmup_iterations: 预热迭代次数
        """
        print("\n" + "="*60 + "\n⏱️ 延迟测试（四阶段测量）\n" + "="*60)
        latency_results = {}

        for bs in batch_sizes:
            print(f"\n📊 测试 Batch Size = {bs}")

            # 重置阶段指标
            self.stage_metrics = {
                'preprocess': LatencyMetrics(),
                'inference': LatencyMetrics(),
                'postprocess': LatencyMetrics(),
                'end_to_end': LatencyMetrics(),
            }

            dummy_input = torch.randn(bs, 3, 224, 224).to(self.device)

            # 预热
            print(f"   🔥 预热 {warmup_iterations} 次...")
            with torch.no_grad():
                for _ in range(warmup_iterations):
                    _ = self.model(dummy_input)
                    if device.type == "npu":
                        torch.npu.synchronize()
            if device.type == "npu":
                torch.npu.empty_cache()

            # 正式测试
            print(f"   📈 测试 {num_iterations} 次...")
            times = []

            for _ in range(num_iterations):
                # 使用四阶段计时
                logits, latencies = self.run_single_inference_with_timing(dummy_input)

                # 记录各阶段延迟
                self.stage_metrics['preprocess'].add(latencies['preprocess_ms'])
                self.stage_metrics['inference'].add(latencies['inference_ms'])
                self.stage_metrics['postprocess'].add(latencies['postprocess_ms'])
                self.stage_metrics['end_to_end'].add(latencies['end_to_end_ms'])

                times.append(latencies['end_to_end_ms'])

            # 汇总统计
            end_to_end = self.stage_metrics['end_to_end']

            # 传统统计
            avg = np.mean(times)
            minv = np.min(times)
            maxv = np.max(times)
            stdv = np.std(times)
            p50 = np.percentile(times, 50)
            p90 = np.percentile(times, 90)
            p95 = np.percentile(times, 95)
            p99 = np.percentile(times, 99)
            throughput = (bs * 1000) / avg

            latency_results[bs] = {
                # 传统指标
                'avg_ms': float(avg),
                'min_ms': float(minv),
                'max_ms': float(maxv),
                'std_ms': float(stdv),
                'p50_ms': float(p50),
                'p90_ms': float(p90),
                'p95_ms': float(p95),
                'p99_ms': float(p99),
                'throughput_samples_per_sec': float(throughput),
                # 四阶段延迟
                'stage_latency': {
                    'preprocess': self.stage_metrics['preprocess'].to_dict(),
                    'inference': self.stage_metrics['inference'].to_dict(),
                    'postprocess': self.stage_metrics['postprocess'].to_dict(),
                    'end_to_end': self.stage_metrics['end_to_end'].to_dict(),
                }
            }

            # 打印结果
            print(f"   📊 端到端延迟: 平均={avg:.2f}ms, P50={p50:.2f}ms, P95={p95:.2f}ms, P99={p99:.2f}ms")
            print(f"   📊 推理延迟  : 平均={self.stage_metrics['inference'].get_avg_ms():.2f}ms")
            print(f"   📊 吞吐量    : {throughput:.1f} samples/sec")

            if device.type == "npu":
                torch.npu.empty_cache()

        self.results['latency'] = latency_results

        # 打印延迟统计表格
        self._print_latency_table(latency_results)

        return latency_results

    def _print_latency_table(self, latency_results):
        """打印延迟统计表格"""
        print(f"\n{'='*80}")
        print(f"📊 延迟统计表格")
        print(f"{'='*80}")
        print(f"{'BS':<4} {'阶段':<12} {'平均(ms)':<12} {'P50(ms)':<10} {'P95(ms)':<10} {'P99(ms)':<10} {'QPS':<10}")
        print(f"{'-'*80}")

        for bs, data in latency_results.items():
            print(f"{bs:<4} {'end_to_end':<12} {data['avg_ms']:<12.3f} {data['p50_ms']:<10.3f} {data['p95_ms']:<10.3f} {data['p99_ms']:<10.3f} {data['throughput_samples_per_sec']:<10.1f}")

            stage = data['stage_latency']
            print(f"{'':<4} {'  inference':<12} {stage['inference']['avg_ms']:<12.3f} {stage['inference']['p50_ms']:<10.3f} {stage['inference']['p95_ms']:<10.3f} {stage['inference']['p99_ms']:<10.3f} {stage['inference']['qps']:<10.1f}")
            print(f"{'-'*80}")

    def benchmark_memory(self, batch_sizes=[1,8,16,32]):
        print("\n" + "="*60 + "\n💾 显存占用测试\n" + "="*60)
        memory_results = {}
        for bs in batch_sizes:
            if device.type == "npu":
                torch.npu.empty_cache()
                torch.npu.reset_peak_memory_stats()
            elif device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            dummy_input = torch.randn(bs,3,224,224).to(self.device)
            with torch.no_grad():
                _ = self.model(dummy_input)
            if device.type == "npu":
                allocated = torch.npu.memory_allocated()/(1024**2)
                reserved  = torch.npu.memory_reserved()/(1024**2)
            elif device.type == "cuda":
                allocated = torch.cuda.memory_allocated()/(1024**2)
                reserved  = torch.cuda.memory_reserved()/(1024**2)
            else:
                allocated = 0
                reserved = 0
            memory_results[bs] = {
                'allocated_mb': float(allocated),
                'reserved_mb': float(reserved),
                'per_sample_mb': float(allocated/bs) if bs>0 else 0
            }
            print(f"BS={bs}: 已分配={allocated:.2f}MB, 已预留={reserved:.2f}MB, 单样本={allocated/bs:.2f}MB")
        self.results['memory'] = memory_results
        return memory_results

    def benchmark_accuracy(self, test_patches, test_labels, batch_size=12):
        """精度测试（优化版：四阶段延迟统计）"""
        print("\n" + "="*60 + "\n🎯 推理精度测试\n" + "="*60)

        preprocessing = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=CONFIG["mean"], std=CONFIG["std"])
        ])

        all_preds = []
        all_targets = []

        # 四阶段延迟统计
        stage_times = {
            'preprocess': [],
            'inference': [],
            'postprocess': [],
            'end_to_end': [],
        }

        self.model.eval()

        for idx in tqdm(range(0, len(test_patches), batch_size), desc="推理"):
            batch_end = min(idx+batch_size, len(test_patches))

            # 端到端计时开始
            t_end_to_end_start = time.perf_counter()

            # 预处理
            t_preprocess_start = time.perf_counter()
            batch_imgs = []
            for item in test_patches[idx:batch_end]:
                try:
                    if isinstance(item, dict):
                        import openslide
                        slide = openslide.OpenSlide(item['wsi_path'])
                        patch = slide.read_region((item['x'], item['y']), item['level'], (item['size'], item['size']))
                        img = Image.fromarray(np.array(patch)[...,0:3])
                        slide.close()
                    else:
                        img = Image.open(item).convert('RGB')
                    img_tensor = preprocessing(img)
                except:
                    img_tensor = torch.zeros(3,224,224)
                batch_imgs.append(img_tensor)
            batch_tensor = torch.stack(batch_imgs).to(self.device)
            t_preprocess_end = time.perf_counter()

            # 推理
            t_inference_start = time.perf_counter()
            with torch.no_grad():
                outputs = self.model(batch_tensor)
            if device.type == "npu":
                torch.npu.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            t_inference_end = time.perf_counter()

            # 后处理
            t_postprocess_start = time.perf_counter()
            logits = outputs['fusion']
            preds = logits.argmax(dim=1).cpu().numpy()
            t_postprocess_end = time.perf_counter()

            # 端到端计时结束
            t_end_to_end_end = time.perf_counter()

            # 记录延迟
            stage_times['preprocess'].append((t_preprocess_end - t_preprocess_start) * 1000)
            stage_times['inference'].append((t_inference_end - t_inference_start) * 1000)
            stage_times['postprocess'].append((t_postprocess_end - t_postprocess_start) * 1000)
            stage_times['end_to_end'].append((t_end_to_end_end - t_end_to_end_start) * 1000)

            all_preds.extend(preds)
            all_targets.extend(test_labels[idx:batch_end])

            del batch_tensor, outputs
            if device.type == "npu":
                torch.npu.empty_cache()

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        # 计算精度指标
        accuracy = accuracy_score(all_targets, all_preds)
        precision = precision_score(all_targets, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_targets, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)
        class_report = classification_report(all_targets, all_preds, target_names=self.class_names, output_dict=True, zero_division=0)
        cm = confusion_matrix(all_targets, all_preds)

        # 计算四阶段延迟统计
        stage_latency_stats = {}
        for stage, times_list in stage_times.items():
            if times_list:
                stage_latency_stats[stage] = {
                    'avg_ms': float(np.mean(times_list)),
                    'min_ms': float(np.min(times_list)),
                    'max_ms': float(np.max(times_list)),
                    'std_ms': float(np.std(times_list)),
                    'p50_ms': float(np.percentile(times_list, 50)),
                    'p90_ms': float(np.percentile(times_list, 90)),
                    'p95_ms': float(np.percentile(times_list, 95)),
                    'p99_ms': float(np.percentile(times_list, 99)),
                    'total_ms': float(np.sum(times_list)),
                }

        print(f"整体准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"精确率: {precision:.4f}, 召回率: {recall:.4f}, F1: {f1:.4f}")

        # 打印四阶段延迟统计
        print(f"\n📊 四阶段延迟统计:")
        print(f"{'阶段':<12} {'平均(ms)':<12} {'P50(ms)':<10} {'P95(ms)':<10} {'P99(ms)':<10}")
        print(f"{'-'*60}")
        for stage in ['preprocess', 'inference', 'postprocess', 'end_to_end']:
            stats = stage_latency_stats[stage]
            print(f"{stage:<12} {stats['avg_ms']:<12.2f} {stats['p50_ms']:<10.2f} {stats['p95_ms']:<10.2f} {stats['p99_ms']:<10.2f}")

        for cname in self.class_names:
            cr = class_report.get(cname, {})
            print(f"{cname:10s}: 精确率={cr.get('precision',0):.3f}, 召回率={cr.get('recall',0):.3f}, F1={cr.get('f1-score',0):.3f}")

        self.results['accuracy'] = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'classification_report': class_report,
            'confusion_matrix': cm.tolist(),
            'stage_latency': stage_latency_stats,
            'total_samples': len(test_patches)
        }
        self.all_preds = all_preds
        self.all_targets = all_targets
        self.cm = cm
        return self.results['accuracy']

    def plot_confusion_matrix(self, output_dir):
        print("\n📊 保存推理混淆矩阵...")
        os.makedirs(output_dir, exist_ok=True)
        plt.figure(figsize=(10,8))
        sns.heatmap(self.cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('推理混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.tight_layout()
        cm_path = os.path.join(output_dir, 'confusion_matrix_infer.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ 混淆矩阵保存: {cm_path}")

    def plot_performance_metrics(self, output_dir):
        print("\n📊 保存性能可视化...")
        os.makedirs(output_dir, exist_ok=True)

        if 'latency' in self.results:
            latency_data = self.results['latency']
            batch_sizes = sorted(latency_data.keys())
            avg_lat = [latency_data[b]['avg_ms'] for b in batch_sizes]
            p95_lat = [latency_data[b]['p95_ms'] for b in batch_sizes]
            p99_lat = [latency_data[b]['p99_ms'] for b in batch_sizes]
            thpt = [latency_data[b]['throughput_samples_per_sec'] for b in batch_sizes]

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))

            # 延迟 vs Batch Size
            ax1 = axes[0]
            ax1.plot(batch_sizes, avg_lat, 'o-', linewidth=2, markersize=8, color='blue', label='Average')
            ax1.plot(batch_sizes, p95_lat, 's--', linewidth=2, markersize=6, color='orange', label='P95')
            ax1.plot(batch_sizes, p99_lat, '^--', linewidth=2, markersize=6, color='red', label='P99')
            ax1.set_xlabel('Batch Size')
            ax1.set_ylabel('Latency (ms)')
            ax1.set_title('Inference Latency vs Batch Size')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 吞吐量 vs Batch Size
            ax2 = axes[1]
            ax2.plot(batch_sizes, thpt, 's-', linewidth=2, markersize=8, color='green')
            ax2.set_xlabel('Batch Size')
            ax2.set_ylabel('Throughput (samples/sec)')
            ax2.set_title('Throughput vs Batch Size')
            ax2.grid(True, alpha=0.3)

            # 四阶段延迟分解（最后一个BS）
            ax3 = axes[2]
            if batch_sizes:
                last_bs = batch_sizes[-1]
                stage = latency_data[last_bs]['stage_latency']
                stages = ['preprocess', 'inference', 'postprocess', 'end_to_end']
                avg_times = [stage[s]['avg_ms'] for s in stages]
                colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
                ax3.bar(stages, avg_times, color=colors, edgecolor='black')
                ax3.set_xlabel('Stage')
                ax3.set_ylabel('Latency (ms)')
                ax3.set_title(f'Stage Latency Breakdown (BS={last_bs})')
                for i, v in enumerate(avg_times):
                    ax3.text(i, v + 0.5, f'{v:.2f}', ha='center', va='bottom')

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'latency_vs_batch.png'), dpi=300, bbox_inches='tight')
            plt.close()

        if 'memory' in self.results:
            memory_data = self.results['memory']
            batch_sizes = sorted(memory_data.keys())
            allocated = [memory_data[b]['allocated_mb'] for b in batch_sizes]
            fig, ax = plt.subplots(figsize=(10,6))
            ax.bar(range(len(batch_sizes)), allocated, color='skyblue', edgecolor='navy')
            ax.set_xticks(range(len(batch_sizes)))
            ax.set_xticklabels(batch_sizes)
            ax.set_xlabel('Batch Size')
            ax.set_ylabel('Memory Usage (MB)')
            ax.set_title('Memory Usage vs Batch Size')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'memory_usage.png'), dpi=300, bbox_inches='tight')
            plt.close()

        if 'accuracy' in self.results:
            cr = self.results['accuracy']['classification_report']
            x = np.arange(len(self.class_names))
            precisions = [cr[c]['precision'] for c in self.class_names if c in cr]
            recalls = [cr[c]['recall'] for c in self.class_names if c in cr]
            f1s     = [cr[c]['f1-score'] for c in self.class_names if c in cr]
            width = 0.25
            fig, ax = plt.subplots(figsize=(10,6))
            ax.bar(x-width, precisions, width, label='Precision', color='skyblue')
            ax.bar(x, recalls, width, label='Recall', color='lightcoral')
            ax.bar(x+width, f1s, width, label='F1', color='lightgreen')
            ax.set_xticks(x)
            ax.set_xticklabels(self.class_names)
            ax.set_xlabel('Class')
            ax.set_ylabel('Score')
            ax.set_title('Per-Class Accuracy Metrics')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'accuracy_metrics.png'),dpi=300,bbox_inches='tight')
            plt.close()

    def generate_report(self, output_path):
        print("\n📊 保存推理全面报告...")
        report = {
            'device': device_type,
            'model_size_mb': getattr(self, 'model_size_mb', 0),
            'results': {
                'performance': self.results.get('latency', {}),
                'memory': self.results.get('memory', {}),
                'accuracy': self.results.get('accuracy', {})
            },
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(output_path, 'w') as f:
            json.dump(report,f,indent=2)
        print(f"✅ 报告保存: {output_path}")
        return report

    def print_summary(self):
        print("\n" + "="*60)
        print("📋 推理性能与精度结果汇总")
        print("="*60)
        print(f"设备: {device_type}")
        print(f"模型大小: {getattr(self,'model_size_mb',0):.2f}MB")

        if 'latency' in self.results:
            latency_data = self.results['latency']
            print("\n⏱️ 性能:")
            print(f"单样本延迟(BS=1): {latency_data[1]['avg_ms']:.2f}ms (P95={latency_data[1]['p95_ms']:.2f}ms)")
            print(f"最大吞吐量: {max([v['throughput_samples_per_sec'] for v in latency_data.values()]):.1f} samples/sec")

        if 'memory' in self.results:
            memory_data = self.results['memory']
            print(f"\n💾 显存占用: 单样本(BS=1): {memory_data[1]['allocated_mb']:.2f}MB")

        if 'accuracy' in self.results:
            acc = self.results['accuracy']
            print(f"\n🎯 精度: 准确率 {acc.get('accuracy',0)*100:.2f}% 精确率 {acc.get('precision',0):.4f} 召回率 {acc.get('recall',0):.4f} F1 {acc.get('f1_score',0):.4f}")

            # 打印四阶段延迟
            if 'stage_latency' in acc:
                sl = acc['stage_latency']
                print(f"\n📊 四阶段延迟:")
                print(f"  预处理  : {sl['preprocess']['avg_ms']:.2f}ms (P95={sl['preprocess']['p95_ms']:.2f}ms)")
                print(f"  推理    : {sl['inference']['avg_ms']:.2f}ms (P95={sl['inference']['p95_ms']:.2f}ms)")
                print(f"  后处理  : {sl['postprocess']['avg_ms']:.2f}ms (P95={sl['postprocess']['p95_ms']:.2f}ms)")
                print(f"  端到端  : {sl['end_to_end']['avg_ms']:.2f}ms (P95={sl['end_to_end']['p95_ms']:.2f}ms)")


def main():
    # 保持原有模型加载路径不变
    MODEL_PATH = "/home/ma-user/work/output/best_model_v2.pth"
    DATA_PATH  = "/home/ma-user/work/patches_v2/final_datasets_v2.pkl"
    OUTPUT_DIR = "/home/ma-user/work/inference_results"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("🎯 BACH分类系统 - 完整推理性能和精度基准测试（优化版）")

    benchmark = InferenceBenchmark(MODEL_PATH, DATA_PATH, device)

    if not benchmark.load_model():
        print("❌ 模型加载失败，退出")
        return

    test_patches, test_labels = benchmark.load_data()
    if test_patches is None:
        print("❌ 测试数据加载失败，退出")
        return

    # 运行测试
    benchmark.benchmark_latency(batch_sizes=[1,2,4,8,16,32], num_iterations=100, warmup_iterations=10)
    benchmark.benchmark_memory(batch_sizes=[1,8,16,32])
    benchmark.benchmark_accuracy(test_patches, test_labels, batch_size=12)

    # 保存结果
    benchmark.plot_confusion_matrix(OUTPUT_DIR)
    benchmark.plot_performance_metrics(OUTPUT_DIR)
    report_path = os.path.join(OUTPUT_DIR, 'inference_report.json')
    benchmark.generate_report(report_path)
    benchmark.print_summary()

    print("\n✅ 完整推理分析完成！")


if __name__ == "__main__":
    main()