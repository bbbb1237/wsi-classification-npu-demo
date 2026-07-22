#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
WSI病理图像推理系统 - 评估标准版
================================================================================
功能：
  - 加载OM模型进行WSI切片推理
  - 多进程Patch提取（num_workers=8）
  - 多流NPU推理（batch_size=128）
  - 智能组织检测（GlobalTissueDetector）
  - 生成标注结果和分类统计

评估配置：
  - num_workers: 8
  - patch_size: 224×224
  - batch_size: 128

使用方法：
  python wsi_inference_fixed.py --input /path/to/wsi/file.svs
  python wsi_inference_fixed.py --input /path/to/wsi/dir --output ./results

作者: Coze Coding
日期: 2025-01-06
================================================================================
"""

import os
import sys
import argparse
import json
import time
import threading
import multiprocessing as mp
import warnings
from datetime import datetime
from collections import Counter, deque

warnings.filterwarnings('ignore')


# ───────────────────────────────────────────────
# Jupyter Notebook 环境兼容性处理
# ───────────────────────────────────────────────
def is_jupyter_environment():
    """检测是否在 Jupyter Notebook 环境中运行"""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


def filter_jupyter_args():
    """过滤 Jupyter Notebook 自动传入的参数"""
    if is_jupyter_environment():
        filtered_args = []
        skip_next = False
        for i, arg in enumerate(sys.argv):
            if skip_next:
                skip_next = False
                continue
            if arg == '-f':
                skip_next = True
                continue
            if arg.startswith('-f='):
                continue
            filtered_args.append(arg)
        sys.argv = filtered_args


# ───────────────────────────────────────────────
# 环境变量配置 - Ascend910B4 NPU
# ───────────────────────────────────────────────
os.environ['ASCEND_DEVICE_ID'] = os.environ.get('ASCEND_DEVICE_ID', '0')
os.environ['ASCEND_AICORE_NUM'] = os.environ.get('ASCEND_AICORE_NUM', '32')
os.environ['ASCEND_CUBE_POLICY'] = os.environ.get('ASCEND_CUBE_POLICY', '2')
os.environ['TASK_QUEUE_ENABLE'] = os.environ.get('TASK_QUEUE_ENABLE', '2')
os.environ['AICPU_PARALLEL'] = os.environ.get('AICPU_PARALLEL', '2')
os.environ['OMP_NUM_THREADS'] = os.environ.get('OMP_NUM_THREADS', '24')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import cv2

try:
    import openslide

    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False
    print("⚠️ openslide未安装，请先安装: pip install openslide-python")

from tqdm import tqdm
from PIL import Image

# ───────────────────────────────────────────────
# 评估标准配置
# ───────────────────────────────────────────────
CONFIG = {
    "patch_size": 224,  # 切图分辨率 224×224
    "batch_size": 128,  # Batch Size 128（评估标准）
    "num_workers": 8,  # 数据加载num_workers=8（评估标准）
    "num_streams": 8,  # NPU推理流数
    "tissue_threshold": 0.1,  # 组织检测阈值
    "queue_initial_size": 64,
    "queue_max_size": 512,
    "model_load_timeout": 120,
    "mp_chunksize": 8,
}

DEFAULT_MODEL_PATH = "/home/ma-user/work/distilled_om_output/distilled_model_bs128.om"
DEFAULT_INPUT_DIR = "/home/ma-user/work/WSI"
DEFAULT_OUTPUT_DIR = "/home/ma-user/work/wsi_inference_output"
CLASS_NAMES = ['Normal', 'Benign', 'InSitu', 'Invasive']

# 归一化参数（ImageNet）
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


# ───────────────────────────────────────────────
# 组织检测器（GlobalTissueDetector）
# ───────────────────────────────────────────────
class GlobalTissueDetector:
    """基于RGB和HSV的双重组织检测器"""

    def __init__(self, kernel_size=25, area_thresh=500):
        self.kernel_size = kernel_size
        self.area_thresh = area_thresh

    def get_tissue_mask(self, slide, level=2):
        """生成组织mask"""
        thumb = slide.read_region((0, 0), level, slide.level_dimensions[level]).convert('RGB')
        img_np = np.array(thumb)

        # RGB和HSV双重检测
        mask = self._detect_tissue_by_rgb(img_np)
        mask_hsv = self._detect_tissue_by_hsv(img_np)
        mask = cv2.bitwise_or(mask, mask_hsv)

        # 形态学操作
        mask = self._morphological_operations(mask)

        # 统计组织比例
        tissue_ratio = np.count_nonzero(mask) / (mask.shape[0] * mask.shape[1])
        print(f"   检测到的组织比例: {tissue_ratio * 100:.1f}%")
        return mask

    def _detect_tissue_by_rgb(self, img_np):
        """基于RGB通道检测组织"""
        r = img_np[:, :, 0].astype(np.float32)
        g = img_np[:, :, 1].astype(np.float32)
        b = img_np[:, :, 2].astype(np.float32)

        not_white = (r < 240) & (g < 240) & (b < 240)
        has_color = (r > g) & (r > b)
        not_dark = (r + g + b) / 3 > 30
        saturation = r - np.minimum(g, b)
        has_saturation = saturation > 10
        not_too_dark = (r > 20) | (g > 20) | (b > 20)

        mask = (not_white & has_color & not_dark & has_saturation & not_too_dark).astype(np.uint8) * 255
        return mask

    def _detect_tissue_by_hsv(self, img_np):
        """基于HSV通道检测组织"""
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[:, :, 0].astype(np.float32), hsv[:, :, 1].astype(np.float32), hsv[:, :, 2].astype(np.float32)
        tissue_hsv = (((h < 25) | (h > 140)) & (s > 20) & (v > 40) & (v < 240)).astype(np.uint8) * 255
        return tissue_hsv

    def _morphological_operations(self, mask):
        """形态学操作：填充孔洞、去除噪点、平滑边界"""

        # 1. 闭运算：填充孔洞
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.kernel_size, self.kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=3)

        # 2. 开运算：去除小噪点
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.kernel_size // 2, self.kernel_size // 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

        # 3. 再次闭运算确保连通性
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # 4. 使用轮廓填充确保完整性
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > self.area_thresh:
                cv2.drawContours(filled, [cnt], -1, 255, -1)

        # 5. 高斯模糊平滑边界
        mask = cv2.GaussianBlur(filled, (5, 5), 0)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        return mask


# ───────────────────────────────────────────────
# 多进程Worker
# ───────────────────────────────────────────────
_worker_slide = None
_worker_mask = None
_mask_level = 2
_scale_x = 1.0
_scale_y = 1.0


def _worker_init_with_mask(slide_path, mask_array, mask_level_param, scale_x_param, scale_y_param):
    """Worker初始化：加载WSI和组织mask"""
    global _worker_slide, _worker_mask, _mask_level, _scale_x, _scale_y
    _worker_slide = openslide.OpenSlide(slide_path)
    _worker_mask = mask_array
    _mask_level = mask_level_param
    _scale_x = scale_x_param
    _scale_y = scale_y_param


def _worker_process(args):
    """Worker处理单个patch"""
    x, y, ps, threshold = args
    global _worker_slide, _worker_mask, _mask_level, _scale_x, _scale_y

    try:
        if _worker_mask is not None:
            x_low, y_low = int(x / _scale_x), int(y / _scale_y)
            patch_mask = _worker_mask[y_low:y_low + max(1, int(ps / _scale_y)),
            x_low:x_low + max(1, int(ps / _scale_x))]
            if patch_mask.size > 0:
                if np.count_nonzero(patch_mask) / patch_mask.size > threshold:
                    patch = _worker_slide.read_region((x, y), 0, (ps, ps)).convert('RGB')
                    return (np.array(patch, dtype=np.uint8), x, y)
    except Exception:
        pass
    return None


# ───────────────────────────────────────────────
# 优化队列
# ───────────────────────────────────────────────
class OptimizedPipelineQueue:
    """优化的多生产者-多消费者队列"""

    def __init__(self, num_workers=4, initial_size=64, max_size=256):
        self.num_workers = num_workers
        self.max_size = max_size
        self.current_max = initial_size
        self.queues = [deque() for _ in range(num_workers)]
        self.locks = [threading.Lock() for _ in range(num_workers)]
        self.conditions = [threading.Condition(lk) for lk in self.locks]
        self.current_worker = 0
        self.balance_lock = threading.Lock()
        self.stats = {'put_count': 0, 'get_count': 0, 'total_wait_time': 0}
        self.stats_lock = threading.Lock()
        self.closed = False

    def _next_worker(self):
        """轮询选择下一个worker"""
        with self.balance_lock:
            wid = self.current_worker
            self.current_worker = (self.current_worker + 1) % self.num_workers
        return wid

    def put_batch(self, items, worker_id=None):
        """批量放入队列"""
        if self.closed:
            return
        wid = worker_id if worker_id is not None else self._next_worker()
        with self.conditions[wid]:
            for item in items:
                self.queues[wid].append(item)
            self.conditions[wid].notify_all()
        with self.stats_lock:
            self.stats['put_count'] += len(items)

    def get_batch(self, worker_id, batch_size=32, timeout=1.0):
        """批量获取数据"""
        batch = []
        deadline = time.time() + timeout
        while len(batch) < batch_size:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            with self.conditions[worker_id]:
                if not self.queues[worker_id]:
                    if self.closed:
                        break
                    self.conditions[worker_id].wait(min(0.05, remaining))
                need = batch_size - len(batch)
                while self.queues[worker_id] and need > 0:
                    batch.append(self.queues[worker_id].popleft())
                    need -= 1
            if self.closed and not self.queues[worker_id]:
                break
        with self.stats_lock:
            self.stats['get_count'] += len(batch)
        return batch

    def size(self):
        """获取队列总大小"""
        return sum(len(q) for q in self.queues)

    def worker_size(self, worker_id):
        """获取单个worker队列大小"""
        return len(self.queues[worker_id])

    def close(self):
        """关闭队列"""
        self.closed = True
        for cond in self.conditions:
            with cond:
                cond.notify_all()

    def get_stats(self):
        """获取统计信息"""
        with self.stats_lock:
            stats = self.stats.copy()
        stats['queue_size'] = self.size()
        stats['current_max'] = self.current_max
        stats['avg_wait_time'] = stats['total_wait_time'] / max(1, stats['get_count'])
        stats['worker_sizes'] = [len(q) for q in self.queues]
        return stats


# ───────────────────────────────────────────────
# NPU多流推理器
# ───────────────────────────────────────────────
class MultiStreamInferencer:
    """NPU多流推理器"""

    def __init__(self, model_path, batch_size, num_streams):
        self.model_path = model_path
        self.batch_size = batch_size
        self.num_streams = num_streams
        self.sessions = []
        self.infer_count = [0] * num_streams
        self.infer_time = [0.0] * num_streams
        self._stat_locks = [threading.Lock() for _ in range(num_streams)]

    def load(self):
        """加载NPU模型"""
        print(f"\n{'=' * 60}")
        print(f"📦 加载NPU模型")
        print(f"   路径   : {self.model_path}")
        print(f"   流数   : {self.num_streams}")
        print(f"   Batch Size: {self.batch_size}")
        print(f"   设备ID : {os.environ.get('ASCEND_DEVICE_ID', '0')}")
        print(f"{'=' * 60}")

        if not os.path.exists(self.model_path):
            print(f"❌ 模型文件不存在: {self.model_path}")
            return False

        size_mb = os.path.getsize(self.model_path) / 1024 / 1024
        print(f"   文件大小: {size_mb:.1f} MB")

        try:
            from ais_bench.infer.interface import InferSession
            print("   ✅ ais_bench 导入成功")
        except ImportError as e:
            print(f"❌ ais_bench导入失败: {e}")
            return False

        load_success = [False]
        load_error = [None]

        def _do_load():
            try:
                for i in range(self.num_streams):
                    print(f"   加载推理流 {i + 1}/{self.num_streams}...", end='', flush=True)
                    session = InferSession(
                        device_id=int(os.environ.get('ASCEND_DEVICE_ID', '0')),
                        model_path=self.model_path
                    )
                    self.sessions.append(session)
                    print(" ✅")
                load_success[0] = True
            except Exception as e:
                load_error[0] = e

        t = threading.Thread(target=_do_load, daemon=True)
        t.start()
        t.join(timeout=CONFIG['model_load_timeout'])

        if t.is_alive():
            print(f"\n❌ 模型加载超时（>{CONFIG['model_load_timeout']}s）")
            return False
        if not load_success[0]:
            print(f"\n❌ 模型加载异常: {load_error[0]}")
            return False

        print(f"\n✅ 全部 {self.num_streams} 个推理流加载成功")
        return True

    def preprocess_batch(self, patches_hwc_list):
        """预处理batch数据"""
        batch = []
        for p in patches_hwc_list:
            p_f32 = p.astype(np.float32) / 255.0
            p_norm = (p_f32 - _MEAN) / _STD
            p_chw = np.transpose(p_norm, (2, 0, 1))
            batch.append(p_chw)
        return np.stack(batch, axis=0).astype(np.float32)

    def infer_only(self, batch_np, stream_id=0):
        """执行推理"""
        t0 = time.time()
        outputs = self.sessions[stream_id].infer([batch_np])
        logits = outputs[-1] if len(outputs) > 1 else outputs[0]
        logits = logits[:, :4].astype(np.float32)
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        with self._stat_locks[stream_id]:
            self.infer_count[stream_id] += 1
            self.infer_time[stream_id] += time.time() - t0
        return preds, probs

    def get_stats(self):
        """获取推理统计"""
        return {
            'infer_count': list(self.infer_count),
            'infer_time': list(self.infer_time),
            'avg_infer_time': [
                self.infer_time[i] / max(1, self.infer_count[i])
                for i in range(self.num_streams)
            ]
        }


# ───────────────────────────────────────────────
# WSI处理器
# ───────────────────────────────────────────────
class WSIProcessor:
    """WSI处理器"""

    def __init__(self, inferencer):
        self.inferencer = inferencer
        self.batch_size = CONFIG['batch_size']
        self.worker_results = [[] for _ in range(inferencer.num_streams)]
        self.extract_finished = threading.Event()
        self.total_patches = 0
        self.patch_queue = None
        self.times = {'extract': 0.0, 'infer': 0.0, 'total': 0.0}
        self.tissue_detector = GlobalTissueDetector()

    def _reset(self):
        """重置状态"""
        self.worker_results = [[] for _ in range(self.inferencer.num_streams)]
        self.extract_finished.clear()
        self.total_patches = 0
        self.times = {'extract': 0.0, 'infer': 0.0, 'total': 0.0}
        self.patch_queue = OptimizedPipelineQueue(
            num_workers=self.inferencer.num_streams,
            initial_size=CONFIG['queue_initial_size'],
            max_size=CONFIG['queue_max_size'],
        )

    def extract_patches(self, wsi_path):
        """提取patches（多进程）"""
        print(f"[提取] 开始（多进程×{CONFIG['num_workers']}）...")
        print(f"[提取] 使用GlobalTissueDetector进行组织检测...")
        t0 = time.time()

        slide = openslide.OpenSlide(wsi_path)
        w, h = slide.dimensions
        ps = CONFIG['patch_size']

        print(f"[提取] 生成组织mask...")
        mask_level = 2
        tissue_mask = self.tissue_detector.get_tissue_mask(slide, level=mask_level)
        mask_h, mask_w = tissue_mask.shape
        scale_x = w / mask_w
        scale_y = h / mask_h

        slide.close()

        coords = [
            (i * ps, j * ps, ps, CONFIG['tissue_threshold'])
            for i in range((w - ps) // ps + 1)
            for j in range((h - ps) // ps + 1)
        ]
        print(f"[提取] WSI: {w}x{h}, {len(coords)}个坐标")

        batch_buf = []
        loc_buf = []
        self.total_patches = 0

        ctx = mp.get_context('fork')
        with ctx.Pool(
                processes=CONFIG['num_workers'],
                initializer=_worker_init_with_mask,
                initargs=(wsi_path, tissue_mask, mask_level, scale_x, scale_y),
        ) as pool:
            for result in tqdm(
                    pool.imap_unordered(
                        _worker_process,
                        coords,
                        chunksize=CONFIG['mp_chunksize'],
                    ),
                    total=len(coords),
                    desc="提取(多进程)",
            ):
                if result is not None:
                    patch_np, x, y = result
                    batch_buf.append(patch_np)
                    loc_buf.append((x, y))
                    self.total_patches += 1
                    if len(batch_buf) >= self.batch_size:
                        self.patch_queue.put_batch(list(zip(batch_buf, loc_buf)))
                        batch_buf = []
                        loc_buf = []

        if batch_buf:
            self.patch_queue.put_batch(list(zip(batch_buf, loc_buf)))

        self.extract_finished.set()
        self.patch_queue.close()
        self.times['extract'] = time.time() - t0
        q_stats = self.patch_queue.get_stats()
        print(f"[提取] 完成, 耗时{self.times['extract']:.1f}s, {self.total_patches}个patch")
        print(f"[队列] 入队{q_stats['put_count']}, 平均等待{q_stats['avg_wait_time'] * 1000:.1f}ms")

    def infer_worker(self, worker_id):
        """推理worker"""
        pending_batch = None
        pending_locs = None
        pending_actual = 0
        batch_count = 0
        patch_count = 0

        while True:
            items = self.patch_queue.get_batch(worker_id, batch_size=self.batch_size, timeout=1.0)

            got_data = len(items) > 0
            fully_done = (
                    not got_data
                    and self.extract_finished.is_set()
                    and len(self.patch_queue.queues[worker_id]) == 0
            )

            if got_data:
                actual_size = len(items)
                patches_cur = [item[0] for item in items]
                locs_cur = [item[1] for item in items]
                if len(patches_cur) < self.batch_size:
                    patches_cur = patches_cur + [patches_cur[0]] * (self.batch_size - len(patches_cur))
                batch_np_cur = self.inferencer.preprocess_batch(patches_cur)
            else:
                batch_np_cur = None
                locs_cur = None
                actual_size = 0

            if pending_batch is not None:
                preds, probs = self.inferencer.infer_only(pending_batch, worker_id)
                for i in range(pending_actual):
                    self.worker_results[worker_id].append({
                        'pred': int(preds[i]),
                        'prob': probs[i].tolist(),
                        'loc': pending_locs[i],
                    })
                batch_count += 1
                patch_count += pending_actual

            pending_batch = batch_np_cur
            pending_locs = locs_cur
            pending_actual = actual_size

            if fully_done:
                if pending_batch is not None:
                    preds, probs = self.inferencer.infer_only(pending_batch, worker_id)
                    for i in range(pending_actual):
                        self.worker_results[worker_id].append({
                            'pred': int(preds[i]),
                            'prob': probs[i].tolist(),
                            'loc': pending_locs[i],
                        })
                    batch_count += 1
                    patch_count += pending_actual
                break

        print(f"[推理{worker_id}] 完成, {batch_count}批次, {patch_count}个patch")

    def process(self, wsi_path):
        """处理WSI文件"""
        print(f"\n{'=' * 60}")
        print(f"🚀 处理: {os.path.basename(wsi_path)}")
        print(f"{'=' * 60}")
        self._reset()
        t0 = time.time()

        infer_threads = []
        for i in range(self.inferencer.num_streams):
            t = threading.Thread(target=self.infer_worker, args=(i,), daemon=True)
            t.start()
            infer_threads.append(t)

        self.extract_patches(wsi_path)

        for t in infer_threads:
            t.join()

        self.times['total'] = time.time() - t0
        self.times['infer'] = self.times['total'] - self.times['extract']

        all_results = []
        for wr in self.worker_results:
            all_results.extend(wr)

        print(f"\n{'=' * 60}")
        print(f"🏆 完成!")
        print(f"{'=' * 60}")
        print(f"  总耗时      : {self.times['total']:.1f}s")
        print(f"  提取(CPU)   : {self.times['extract']:.1f}s")
        print(f"  推理(NPU)   : {self.times['infer']:.1f}s")
        print(f"  有效Patches : {len(all_results)}")

        if all_results:
            fps = len(all_results) / max(self.times['total'], 0.001)
            preds = [r['pred'] for r in all_results]
            probs = np.array([r['prob'] for r in all_results])
            wsi_probs = np.mean(probs, axis=0)
            wsi_pred = int(np.argmax(wsi_probs))
            counts = Counter(preds)
            print(f"  吞吐量(FPS) : {fps:.1f}")
            print(f"\n📊 WSI诊断结果:")
            print(f"  最终诊断: {CLASS_NAMES[wsi_pred]} (置信度: {wsi_probs[wsi_pred]:.3f})")
            print(f"\n📊 Patch分布:")
            for i, name in enumerate(CLASS_NAMES):
                c = counts.get(i, 0)
                p = c / len(preds) * 100
                bar = '█' * int(p / 5)
                print(f"  {name:8s}: {c:5d} ({p:5.1f}%) {bar}")
            print(f"\n📈 NPU推理流统计:")
            stats = self.inferencer.get_stats()
            for i in range(self.inferencer.num_streams):
                avg_ms = stats['avg_infer_time'][i] * 1000
                print(f"  流{i}: {stats['infer_count'][i]:4d}批次 | 平均{avg_ms:.1f}ms/批")
            q = self.patch_queue.get_stats()
            print(f"\n📋 队列统计:")
            print(f"  入队: {q['put_count']} | 出队: {q['get_count']}")
        else:
            print("⚠️  无有效Patch，检查tissue_threshold或WSI文件路径")

        self._save_result(os.path.basename(wsi_path), all_results)
        return all_results, self.times['total']

    def _save_result(self, wsi_name, all_results):
        """保存推理结果"""
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if not all_results:
            result = {
                'wsi_name': wsi_name,
                'wsi_pred': 'Unknown',
                'wsi_pred_idx': -1,
                'wsi_probs': [0.0] * 4,
                'patch_count': 0,
                'distribution': {},
                'timing': {
                    'total_s': round(self.times['total'], 2),
                    'extract_s': round(self.times['extract'], 2),
                    'infer_s': round(self.times['infer'], 2),
                    'fps': 0.0,
                },
                'timestamp': datetime.now().isoformat(),
            }
        else:
            preds = [r['pred'] for r in all_results]
            probs = np.array([r['prob'] for r in all_results])
            wsi_probs = np.mean(probs, axis=0)
            wsi_pred = int(np.argmax(wsi_probs))
            fps = len(preds) / max(self.times['total'], 0.001)
            result = {
                'wsi_name': wsi_name,
                'wsi_pred': CLASS_NAMES[wsi_pred],
                'wsi_pred_idx': wsi_pred,
                'wsi_probs': [round(float(p), 4) for p in wsi_probs],
                'patch_count': len(preds),
                'distribution': {CLASS_NAMES[k]: int(v) for k, v in Counter(preds).items()},
                'timing': {
                    'total_s': round(self.times['total'], 2),
                    'extract_s': round(self.times['extract'], 2),
                    'infer_s': round(self.times['infer'], 2),
                    'fps': round(fps, 1),
                },
                'config': {
                    'patch_size': CONFIG['patch_size'],
                    'batch_size': CONFIG['batch_size'],
                    'num_workers': CONFIG['num_workers'],
                    'num_streams': CONFIG['num_streams'],
                },
                'hardware': {
                    'ascend_device_id': os.environ.get('ASCEND_DEVICE_ID'),
                    'ascend_aicore_num': os.environ.get('ASCEND_AICORE_NUM'),
                    'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
                },
                'timestamp': datetime.now().isoformat(),
            }
        path = os.path.join(OUTPUT_DIR, f"{wsi_name}_result.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 结果已保存: {path}")


# ───────────────────────────────────────────────
# 工具函数
# ───────────────────────────────────────────────
def find_wsi_files(directory):
    """查找WSI文件"""
    exts = {'.svs', '.tif', '.tiff', '.mrxs', '.ndpi', '.scn', '.bif'}
    files = []
    for root, _, filenames in os.walk(directory):
        for f in filenames:
            if os.path.splitext(f.lower())[1] in exts:
                files.append(os.path.join(root, f))
    return sorted(files)


def check_cann_env():
    """检查CANN环境"""
    ascend_home = os.environ.get('ASCEND_HOME_PATH', '')
    toolkit_home = os.environ.get('ASCEND_TOOLKIT_HOME', '')
    if not ascend_home and not toolkit_home:
        print("\n⚠️  未检测到CANN环境变量")
        print("   请执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh")
        return False
    print(f"   ✅ CANN环境: {ascend_home or toolkit_home}")
    return True


def check_npu_status():
    """检查NPU状态"""
    print("\n🔍 检查NPU状态...")
    os.system("npu-smi info 2>/dev/null | head -15")


# ───────────────────────────────────────────────
# 主函数
# ───────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='WSI病理图像推理系统 - 评估标准版')
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT_DIR, help='WSI文件或目录路径')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH, help='OM模型路径')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT_DIR, help='输出目录')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch Size (默认128)')
    parser.add_argument('--num_workers', type=int, default=8, help='数据加载workers (默认8)')
    parser.add_argument('--num_streams', type=int, default=8, help='NPU推理流数 (默认8)')
    parser.add_argument('--tissue_threshold', type=float, default=0.1, help='组织检测阈值')

    # 处理Jupyter Notebook环境的参数
    if is_jupyter_environment():
        # Jupyter环境：移除f参数
        filter_jupyter_args()

    try:
        args = parser.parse_args()
    except SystemExit:
        # 如果参数解析失败，使用默认值并提示
        print("\n⚠️  参数解析失败，使用默认配置继续运行...")
        args = argparse.Namespace(
            input=DEFAULT_INPUT_DIR,
            model=DEFAULT_MODEL_PATH,
            output=DEFAULT_OUTPUT_DIR,
            batch_size=128,
            num_workers=8,
            num_streams=8,
            tissue_threshold=0.1
        )

    # 更新配置
    CONFIG['batch_size'] = args.batch_size
    CONFIG['num_workers'] = args.num_workers
    CONFIG['num_streams'] = args.num_streams
    CONFIG['tissue_threshold'] = args.tissue_threshold

    global OUTPUT_DIR
    OUTPUT_DIR = args.output

    print("=" * 80)
    print("🚀 WSI病理图像推理系统 - 评估标准版")
    print("=" * 80)
    print(f"\n评估标准配置:")
    print(f"  切图分辨率     : {CONFIG['patch_size']}×{CONFIG['patch_size']}")
    print(f"  Batch Size     : {CONFIG['batch_size']}")
    print(f"  Num Workers    : {CONFIG['num_workers']}")
    print(f"  NPU推理流数    : {CONFIG['num_streams']}")
    print(f"  组织检测阈值   : {CONFIG['tissue_threshold']}")
    print(f"\n硬件配置:")
    print(f"  NPU Device ID  : {os.environ['ASCEND_DEVICE_ID']}")
    print(f"  AI Core Num    : {os.environ['ASCEND_AICORE_NUM']}")
    print(f"  OMP Threads    : {os.environ['OMP_NUM_THREADS']}")
    print(f"  Cube Policy    : {os.environ['ASCEND_CUBE_POLICY']}")
    print(f"  Task Queue     : {os.environ['TASK_QUEUE_ENABLE']}")
    print("=" * 80)

    check_cann_env()
    check_npu_status()

    # 验证模型文件
    print(f"\n🔍 验证模型文件...")
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        print(f"\n请使用量化工具生成OM模型:")
        print(f"  python assets/量化.py --batch_size 128")
        return 1
    size_mb = os.path.getsize(args.model) / 1024 / 1024
    print(f"   ✅ 模型文件: {size_mb:.1f} MB")

    # 查找WSI文件
    print(f"\n🔍 扫描WSI路径: {args.input}")
    if os.path.isfile(args.input):
        wsi_files = [args.input]
    elif os.path.isdir(args.input):
        wsi_files = find_wsi_files(args.input)
    else:
        print(f"\n⚠️  输入路径不存在: {args.input}")
        print(f"   正在尝试使用默认路径: {DEFAULT_INPUT_DIR}")
        if os.path.isdir(DEFAULT_INPUT_DIR):
            args.input = DEFAULT_INPUT_DIR
            wsi_files = find_wsi_files(DEFAULT_INPUT_DIR)
            print(f"   ✅ 找到默认路径")
        else:
            print(f"❌ 默认路径也不存在: {DEFAULT_INPUT_DIR}")
            print(f"\n💡 提示：请使用 --input 参数指定WSI文件或目录")
            print(f"   示例: python wsi_inference_fixed.py --input /path/to/wsi.svs")
            return 1

    if not wsi_files:
        print("❌ 未找到WSI文件")
        print(f"\n💡 提示：请确保以下之一：")
        print(f"   1. 指定的路径包含WSI文件（.svs, .tif, .tiff等）")
        print(f"   2. 路径本身是WSI文件")
        print(f"   3. 检查文件权限")
        return 1

    print(f"✅ 找到 {len(wsi_files)} 个WSI文件:")
    for i, f in enumerate(wsi_files):
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"   [{i + 1}] {os.path.basename(f)} ({size_mb:.1f} MB)")

    # 初始化推理器
    print(f"\n📦 初始化NPU推理器...")
    inferencer = MultiStreamInferencer(
        model_path=args.model,
        batch_size=CONFIG['batch_size'],
        num_streams=CONFIG['num_streams'],
    )

    if not inferencer.load():
        print("\n❌ 模型加载失败，退出")
        return 1

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 处理所有WSI文件
    processor = WSIProcessor(inferencer)
    all_timings = []

    for idx, wsi_path in enumerate(wsi_files):
        print(f"\n{'#' * 60}")
        print(f"# 进度: {idx + 1}/{len(wsi_files)}")
        print(f"# 文件: {os.path.basename(wsi_path)}")
        print(f"{'#' * 60}")
        try:
            results, elapsed = processor.process(wsi_path)
            all_timings.append({
                'file': os.path.basename(wsi_path),
                'elapsed': round(elapsed, 2),
                'patches': len(results),
                'fps': round(len(results) / max(elapsed, 0.001), 1),
            })
        except Exception as e:
            print(f"❌ 处理失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 输出汇总统计
    if all_timings:
        total_time = sum(t['elapsed'] for t in all_timings)
        total_patches = sum(t['patches'] for t in all_timings)
        avg_fps = total_patches / max(total_time, 0.001)
        print(f"\n{'=' * 60}")
        print(f"📊 全部处理完成 - 汇总统计")
        print(f"{'=' * 60}")
        print(f"  处理文件数  : {len(all_timings)}")
        print(f"  总耗时      : {total_time:.1f}s")
        print(f"  总Patch数   : {total_patches}")
        print(f"  平均吞吐量  : {avg_fps:.1f} FPS")
        print(f"\n  {'文件名':<35} {'耗时':>8} {'Patch数':>8} {'FPS':>8}")
        print(f"  {'-' * 62}")
        for t in all_timings:
            print(f"  {t['file']:<35} {t['elapsed']:>7.1f}s {t['patches']:>8d} {t['fps']:>7.1f}")

        # 保存汇总
        summary_path = os.path.join(OUTPUT_DIR, "summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump({
                'config': {
                    'patch_size': CONFIG['patch_size'],
                    'batch_size': CONFIG['batch_size'],
                    'num_workers': CONFIG['num_workers'],
                    'num_streams': CONFIG['num_streams'],
                },
                'total_files': len(all_timings),
                'total_time_s': round(total_time, 2),
                'total_patches': total_patches,
                'avg_fps': round(avg_fps, 1),
                'details': all_timings,
                'timestamp': datetime.now().isoformat(),
            }, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 汇总结果已保存: {summary_path}")

    print(f"\n🏁 全部完成！")
    return 0


if __name__ == '__main__':
    sys.exit(main())