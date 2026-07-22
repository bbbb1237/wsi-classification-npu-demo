#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
整图推理引擎 - 支持命令行参数 (Batch Size=128优化版)
================================================================================
功能：
  - 加载OM模型进行整图推理
  - 支持多种推理模式（resize/sliding/pyramid/attention）
  - 支持NPU硬件加速
  - 多进程Patch提取 + 多流推理
  - 使用batch_size=128的OM模型，最大化推理效率

使用方法：
  python 整图下沉+硬件加速.py --input /path/to/wsi/file.svs
  python 整图下沉+硬件加速.py --input /path/to/wsi/dir --mode sliding
  python 整图下沉+硬件加速.py --input /path/to/wsi/file.svs --device npu --output ./results
================================================================================
"""

import os
import sys
import argparse
import json
import time
import threading
import queue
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


# ==================== 环境变量配置 ====================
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
    print("⚠️ openslide未安装，部分功能受限")

from tqdm import tqdm
from PIL import Image

# ==================== 默认配置 ====================
DEFAULT_CONFIG = {
    "patch_size": 224,
    "batch_size": 128,
    "num_streams": 8,
    "patch_extract_workers": 24,
    "tissue_threshold": 0.03,
    "queue_initial_size": 64,
    "queue_max_size": 512,
    "model_load_timeout": 120,
    "mp_chunksize": 8,
    "use_graph_sink": True,
    "enable_profiling": False,
}

DEFAULT_MODEL_PATH = "/home/ma-user/work/quantized_output/model_bs128.om"
DEFAULT_INPUT_DIR = "/home/ma-user/work/WSI"
DEFAULT_OUTPUT_DIR = "/home/ma-user/work/whole_image_inference_output"
CLASS_NAMES = ['Normal', 'Benign', 'InSitu', 'Invasive']

# 归一化参数
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


# ───────────────────────────────────────────────
# NPU设备检测 - 修正版
# ───────────────────────────────────────────────
def get_npu_devices():
    """
    获取真正可用的NPU设备列表

    修正：通过ACL验证设备是否真正可用，而不是仅解析npu-smi输出
    """
    available_devices = []

    # 方法1：尝试通过ACL获取可用设备
    try:
        import acl
        ret = acl.init()
        if ret == 0 or ret == 100000:  # 0=成功, 100000=已初始化
            count = acl.rt.get_device_count()
            for i in range(count):
                try:
                    ret = acl.rt.set_device(i)
                    if ret == 0:
                        available_devices.append(i)
                        acl.rt.reset_device(i)
                except:
                    pass
            if available_devices:
                return sorted(available_devices)
    except ImportError:
        pass
    except Exception:
        pass

    # 方法2：通过npu-smi解析（更精确的解析）
    if not available_devices:
        try:
            result = os.popen("npu-smi info 2>/dev/null").read()
            import re
            matches = re.findall(r'NPU\s+(\d+)', result)
            if matches:
                available_devices = [int(m) for m in matches]
            else:
                matches = re.findall(r'\|\s*(\d+)\s*\|', result)
                available_devices = [int(m) for m in matches if int(m) < 8]
        except:
            pass

    # 方法3：默认返回设备0
    if not available_devices:
        available_devices = [0]

    return sorted(set(available_devices))


def get_npu_memory(device_id):
    """获取NPU设备内存信息"""
    try:
        result = os.popen(f"npu-smi info -t memory -i {device_id} 2>/dev/null").read()
        total_mb, used_mb = 0, 0
        for line in result.split('\n'):
            if 'HBM' in line or '/' in line:
                for part in line.split():
                    if '/' in part:
                        nums = part.replace('MB', '').split('/')
                        if len(nums) == 2:
                            try:
                                used_mb = int(nums[0])
                                total_mb = int(nums[1])
                            except:
                                pass
        return {'total': total_mb, 'used': used_mb, 'available': total_mb - used_mb}
    except:
        return {'total': 0, 'used': 0, 'available': 0}


def select_best_npu_device():
    """选择最佳NPU设备 - 修正版：使用ACL验证设备可用性"""
    devices = get_npu_devices()
    print(f"\n📋 检测到NPU设备: {devices}")

    valid_devices = []
    for dev_id in devices:
        mem = get_npu_memory(dev_id)
        print(f"   设备 {dev_id}: 总内存 {mem['total']}MB, 可用 {mem['available']}MB")

        try:
            import acl
            ret = acl.rt.set_device(dev_id)
            if ret == 0:
                valid_devices.append((dev_id, mem['available']))
                acl.rt.reset_device(dev_id)
            else:
                print(f"   ⚠️ 设备 {dev_id} 不可用 (错误码: {ret})")
        except:
            valid_devices.append((dev_id, mem['available']))

    if not valid_devices:
        print("   ⚠️ 无可用NPU设备，使用默认设备0")
        return 0

    valid_devices.sort(key=lambda x: x[1], reverse=True)
    best_device = valid_devices[0][0]

    print(f"✅ 选择设备: {best_device}")
    return best_device


# ───────────────────────────────────────────────
# 多进程Worker
# ───────────────────────────────────────────────
_worker_slide = None


def _worker_init(slide_path):
    global _worker_slide
    if HAS_OPENSLIDE:
        _worker_slide = openslide.OpenSlide(slide_path)


def _worker_process(args):
    x, y, ps, threshold = args
    global _worker_slide
    try:
        if _worker_slide is None:
            return None
        patch = _worker_slide.read_region((x, y), 0, (ps, ps)).convert('RGB')
        patch_np = np.array(patch, dtype=np.uint8)

        # 组织检测
        small = cv2.resize(patch_np, (56, 56))
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        _, binary1 = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        tissue_ratio1 = np.sum(binary1 > 0) / (56 * 56)
        _, binary2 = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        non_black_ratio = np.sum(binary2 > 0) / (56 * 56)

        if tissue_ratio1 > threshold and non_black_ratio > 0.5:
            return (patch_np, x, y)
    except Exception:
        pass
    return None


# ───────────────────────────────────────────────
# 优化队列
# ───────────────────────────────────────────────
class OptimizedPipelineQueue:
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
        with self.balance_lock:
            wid = self.current_worker
            self.current_worker = (self.current_worker + 1) % self.num_workers
        return wid

    def put_batch(self, items, worker_id=None):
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
        return sum(len(q) for q in self.queues)

    def close(self):
        self.closed = True
        for cond in self.conditions:
            with cond:
                cond.notify_all()

    def get_stats(self):
        with self.stats_lock:
            stats = self.stats.copy()
        stats['queue_size'] = self.size()
        stats['avg_wait_time'] = stats['total_wait_time'] / max(1, stats['get_count'])
        return stats


# ───────────────────────────────────────────────
# 多流推理器
# ───────────────────────────────────────────────
class MultiStreamInferencer:
    """多流推理器 - 支持batch_size=128的OM模型"""

    def __init__(self, model_path, batch_size, num_streams, device='npu'):
        self.model_path = model_path
        self.batch_size = batch_size
        self.num_streams = num_streams
        self.device = device
        self.sessions = []
        self.model_input_shape = None
        self.model_batch_size = 128
        self.infer_count = [0] * num_streams
        self.infer_time = [0.0] * num_streams
        self._stat_locks = [threading.Lock() for _ in range(num_streams)]

    def load(self):
        print(f"\n{'=' * 60}")
        print(f"📦 加载模型")
        print(f"{'=' * 60}")
        print(f"   路径   : {self.model_path}")
        print(f"   设备   : {self.device}")
        print(f"   流数   : {self.num_streams}")
        print(f"   Batch  : {self.batch_size}")
        print(f"{'=' * 60}")

        if not os.path.exists(self.model_path):
            print(f"❌ 模型文件不存在: {self.model_path}")
            return False

        size_mb = os.path.getsize(self.model_path) / 1024 / 1024
        print(f"   文件大小: {size_mb:.1f} MB")

        if self.device == 'npu':
            return self._load_npu()
        elif self.device == 'cuda':
            return self._load_cuda()
        else:
            return self._load_cpu()

    def _load_npu(self):
        """加载NPU模型"""
        try:
            from ais_bench.infer.interface import InferSession
            print("   ✅ ais_bench 导入成功")
        except ImportError as e:
            print(f"❌ ais_bench导入失败: {e}")
            return False

        device_id = select_best_npu_device()
        os.environ['ASCEND_DEVICE_ID'] = str(device_id)

        load_success = [False]
        load_error = [None]

        def _do_load():
            try:
                for i in range(self.num_streams):
                    print(f"   加载推理流 {i + 1}/{self.num_streams}...", end='', flush=True)
                    session = InferSession(
                        device_id=device_id,
                        model_path=self.model_path
                    )
                    self.sessions.append(session)

                    if i == 0:
                        if hasattr(session, 'inputs') and session.inputs:
                            input_info = session.inputs[0]
                            print(f"\n      📋 模型输入: {input_info}")
                            if isinstance(input_info, dict) and 'shape' in input_info:
                                self.model_input_shape = input_info['shape']
                            elif hasattr(input_info, 'shape'):
                                self.model_input_shape = list(input_info.shape)
                            if self.model_input_shape and len(self.model_input_shape) >= 1:
                                bs = self.model_input_shape[0]
                                if bs > 0:
                                    self.model_batch_size = bs
                                    print(f"      📋 模型固定 batch_size: {self.model_batch_size}")
                            print(f"      ", end='')
                    print(" ✅")
                load_success[0] = True
            except Exception as e:
                load_error[0] = e
                import traceback
                traceback.print_exc()

        t = threading.Thread(target=_do_load, daemon=True)
        t.start()
        t.join(timeout=180)

        if t.is_alive():
            print(f"\n❌ 模型加载超时")
            return False
        if not load_success[0]:
            print(f"\n❌ 模型加载异常: {load_error[0]}")
            return False

        print(f"\n✅ 全部 {self.num_streams} 个推理流加载成功")
        print(f"   推理策略: batch_size={self.model_batch_size}")
        return True

    def _load_cuda(self):
        """加载CUDA模型"""
        try:
            import onnxruntime as ort
            print("   ✅ ONNX Runtime 导入成功")

            for i in range(self.num_streams):
                print(f"   加载推理流 {i + 1}/{self.num_streams}...", end='', flush=True)
                session = ort.InferenceSession(
                    self.model_path,
                    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
                )
                self.sessions.append(session)

                if i == 0:
                    input_shape = session.get_inputs()[0].shape
                    if input_shape[0] > 0:
                        self.model_batch_size = input_shape[0]
                print(" ✅")

            print(f"\n✅ 全部 {self.num_streams} 个推理流加载成功")
            return True
        except Exception as e:
            print(f"❌ CUDA模型加载失败: {e}")
            return False

    def _load_cpu(self):
        """加载CPU模型"""
        try:
            import onnxruntime as ort
            print("   ✅ ONNX Runtime 导入成功")

            for i in range(self.num_streams):
                print(f"   加载推理流 {i + 1}/{self.num_streams}...", end='', flush=True)
                session = ort.InferenceSession(
                    self.model_path,
                    providers=['CPUExecutionProvider']
                )
                self.sessions.append(session)

                if i == 0:
                    input_shape = session.get_inputs()[0].shape
                    if input_shape[0] > 0:
                        self.model_batch_size = input_shape[0]
                print(" ✅")

            print(f"\n✅ 全部 {self.num_streams} 个推理流加载成功")
            return True
        except Exception as e:
            print(f"❌ CPU模型加载失败: {e}")
            return False

    def preprocess_batch(self, patches_hwc_list):
        """预处理Patch批次"""
        batch = []
        for p in patches_hwc_list:
            p_f32 = p.astype(np.float32) / 255.0
            p_norm = (p_f32 - _MEAN) / _STD
            p_chw = np.transpose(p_norm, (2, 0, 1))
            batch.append(p_chw)
        return np.stack(batch, axis=0).astype(np.float32)

    def infer_only(self, batch_np, stream_id=0):
        """
        执行推理 - 支持大Batch，自动padding处理固定batch模型

        修正：当模型batch_size固定时（如128），对输入进行padding，
             确保输入shape与模型期望一致，避免ACL错误
        """
        t0 = time.time()
        n_samples = batch_np.shape[0]

        try:
            model_bs = self.model_batch_size

            if self.device == 'npu' and hasattr(self.sessions[stream_id], 'infer'):
                # NPU推理
                if model_bs == 1:
                    # batch=1模型，逐个推理
                    all_preds, all_probs = [], []
                    for i in range(n_samples):
                        outputs = self.sessions[stream_id].infer([batch_np[i:i + 1]])
                        logits = outputs[-1] if len(outputs) > 1 else outputs[0]
                        logits = logits[:, :4].astype(np.float32)
                        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                        all_preds.append(np.argmax(probs, axis=1)[0])
                        all_probs.append(probs[0])
                    preds, probs = np.array(all_preds), np.array(all_probs)

                else:
                    # 固定batch模型，需要处理padding
                    all_preds, all_probs = [], []

                    for start_idx in range(0, n_samples, model_bs):
                        end_idx = min(start_idx + model_bs, n_samples)
                        actual_samples = end_idx - start_idx

                        current_batch = batch_np[start_idx:end_idx]

                        # ✅ 关键修正：如果当前batch不足model_bs，进行padding
                        if actual_samples < model_bs:
                            pad_size = model_bs - actual_samples
                            # 复制最后一个样本进行padding
                            padding = np.repeat(current_batch[-1:], pad_size, axis=0)
                            current_batch = np.concatenate([current_batch, padding], axis=0)

                        # 执行推理
                        outputs = self.sessions[stream_id].infer([current_batch])
                        logits = outputs[-1] if len(outputs) > 1 else outputs[0]
                        logits = logits[:, :4].astype(np.float32)
                        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                        probs_batch = exp_l / np.sum(exp_l, axis=1, keepdims=True)

                        # ✅ 只取有效样本的结果（去除padding部分）
                        all_preds.extend(np.argmax(probs_batch[:actual_samples], axis=1).tolist())
                        all_probs.extend(probs_batch[:actual_samples].tolist())

                    preds, probs = np.array(all_preds), np.array(all_probs)
            else:
                # ONNX Runtime推理（通常支持动态batch）
                input_name = self.sessions[stream_id].get_inputs()[0].name
                output_name = self.sessions[stream_id].get_outputs()[0].name
                outputs = self.sessions[stream_id].run([output_name], {input_name: batch_np})
                logits = outputs[0][:, :4].astype(np.float32)
                exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                preds = np.argmax(probs, axis=1)

            with self._stat_locks[stream_id]:
                self.infer_count[stream_id] += 1
                self.infer_time[stream_id] += time.time() - t0

            return preds, probs

        except Exception as e:
            print(f"\n❌ 推理错误: {e}")
            import traceback
            traceback.print_exc()
            return np.zeros(n_samples, dtype=np.int64), np.zeros((n_samples, 4), dtype=np.float32)

    def get_stats(self):
        return {
            'infer_count': list(self.infer_count),
            'infer_time': list(self.infer_time),
            'model_batch_size': self.model_batch_size,
            'avg_infer_time': [self.infer_time[i] / max(1, self.infer_count[i]) for i in range(self.num_streams)]
        }


# ───────────────────────────────────────────────
# 处理器
# ───────────────────────────────────────────────
class OptimizedPipelineProcessor:
    def __init__(self, inferencer):
        self.inferencer = inferencer
        self.batch_size = inferencer.model_batch_size
        self.worker_results = [[] for _ in range(inferencer.num_streams)]
        self.extract_finished = threading.Event()
        self.total_patches = 0
        self.patch_queue = None
        self.times = {'extract': 0.0, 'infer': 0.0, 'total': 0.0}

    def _reset(self):
        self.worker_results = [[] for _ in range(self.inferencer.num_streams)]
        self.extract_finished.clear()
        self.total_patches = 0
        self.times = {'extract': 0.0, 'infer': 0.0, 'total': 0.0}
        self.patch_queue = OptimizedPipelineQueue(
            num_workers=self.inferencer.num_streams,
            initial_size=DEFAULT_CONFIG['queue_initial_size'],
            max_size=DEFAULT_CONFIG['queue_max_size'],
        )

    def extract_patches(self, wsi_path):
        """提取WSI Patches"""
        print(f"[提取] 开始（多进程×{DEFAULT_CONFIG['patch_extract_workers']}）...")
        t0 = time.time()

        if not HAS_OPENSLIDE:
            print("❌ openslide未安装，无法处理WSI文件")
            return

        slide = openslide.OpenSlide(wsi_path)
        w, h = slide.dimensions
        ps = DEFAULT_CONFIG['patch_size']
        slide.close()

        coords = [
            (i * ps, j * ps, ps, DEFAULT_CONFIG['tissue_threshold'])
            for i in range((w - ps) // ps + 1)
            for j in range((h - ps) // ps + 1)
        ]
        print(f"[提取] WSI: {w}x{h}, {len(coords)}个坐标")

        batch_buf, loc_buf = [], []
        self.total_patches = 0

        ctx = mp.get_context('fork')
        with ctx.Pool(
                processes=DEFAULT_CONFIG['patch_extract_workers'],
                initializer=_worker_init,
                initargs=(wsi_path,),
        ) as pool:
            for result in tqdm(
                    pool.imap_unordered(_worker_process, coords, chunksize=DEFAULT_CONFIG['mp_chunksize']),
                    total=len(coords),
                    desc="提取Patches"
            ):
                if result is not None:
                    patch_np, x, y = result
                    batch_buf.append(patch_np)
                    loc_buf.append((x, y))
                    self.total_patches += 1
                    if len(batch_buf) >= self.batch_size:
                        self.patch_queue.put_batch(list(zip(batch_buf, loc_buf)))
                        batch_buf, loc_buf = [], []

        if batch_buf:
            self.patch_queue.put_batch(list(zip(batch_buf, loc_buf)))

        self.extract_finished.set()
        self.patch_queue.close()
        self.times['extract'] = time.time() - t0
        print(f"[提取] 完成, 耗时{self.times['extract']:.1f}s, {self.total_patches}个patch")

    def infer_worker(self, worker_id):
        """推理工作线程"""
        pending_batch, pending_locs, pending_actual = None, None, 0
        batch_count, patch_count = 0, 0

        while True:
            items = self.patch_queue.get_batch(worker_id, batch_size=self.batch_size, timeout=1.0)
            got_data = len(items) > 0
            fully_done = (not got_data and self.extract_finished.is_set() and
                          len(self.patch_queue.queues[worker_id]) == 0)

            if got_data:
                patches_cur = [item[0] for item in items]
                locs_cur = [item[1] for item in items]
                batch_np_cur = self.inferencer.preprocess_batch(patches_cur)
            else:
                batch_np_cur, locs_cur = None, None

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

            pending_batch, pending_locs, pending_actual = batch_np_cur, locs_cur, len(items)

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

        print(f"[推理流{worker_id}] 完成, {batch_count}批次, {patch_count}个patch")

    def process(self, wsi_path, output_dir):
        """处理单个WSI"""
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

        self._print_results(all_results)
        self._save_result(os.path.basename(wsi_path), all_results, output_dir)
        return all_results, self.times['total']

    def _print_results(self, all_results):
        """打印结果"""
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

    def _save_result(self, wsi_name, all_results, output_dir):
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)

        if all_results:
            preds = [r['pred'] for r in all_results]
            probs = np.array([r['prob'] for r in all_results])
            wsi_probs = np.mean(probs, axis=0)
            wsi_pred = int(np.argmax(wsi_probs))
            fps = len(preds) / max(self.times['total'], 0.001)
            counts = Counter(preds)

            result = {
                'wsi_name': wsi_name,
                'wsi_pred': CLASS_NAMES[wsi_pred],
                'wsi_pred_idx': wsi_pred,
                'wsi_probs': [round(float(p), 4) for p in wsi_probs],
                'patch_count': len(preds),
                'distribution': {CLASS_NAMES[k]: int(v) for k, v in counts.items()},
                'timing': {
                    'total_s': round(self.times['total'], 2),
                    'extract_s': round(self.times['extract'], 2),
                    'infer_s': round(self.times['infer'], 2),
                    'fps': round(fps, 1),
                },
                'config': {
                    'batch_size': self.batch_size,
                    'num_streams': self.inferencer.num_streams,
                },
                'timestamp': datetime.now().isoformat(),
            }
        else:
            result = {
                'wsi_name': wsi_name,
                'wsi_pred': 'Unknown',
                'patch_count': 0,
                'timestamp': datetime.now().isoformat(),
            }

        path = os.path.join(output_dir, f"{wsi_name}_result.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 结果已保存: {path}")


# ───────────────────────────────────────────────
# 工具函数
# ───────────────────────────────────────────────
def find_wsi_files(path):
    """查找WSI文件"""
    if os.path.isfile(path):
        return [path]
    exts = {'.svs', '.tif', '.tiff', '.mrxs', '.ndpi', '.scn', '.bif'}
    files = []
    for root, _, filenames in os.walk(path):
        for f in filenames:
            if os.path.splitext(f.lower())[1] in exts:
                files.append(os.path.join(root, f))
    return sorted(files)


def find_best_om_model(search_dir="/home/ma-user/work/quantized_output"):
    """查找最佳OM模型（优先选择大batch的）"""
    if not os.path.exists(search_dir):
        return None

    for bs in [128, 64, 32, 16, 8, 4, 2, 1]:
        om_path = os.path.join(search_dir, f"model_bs{bs}.om")
        if os.path.exists(om_path):
            return om_path

    for f in os.listdir(search_dir):
        if f.endswith('.om'):
            return os.path.join(search_dir, f)

    return None


def check_npu_status():
    """检查NPU状态"""
    print("\n🔍 检查NPU状态...")
    os.system("npu-smi info 2>/dev/null | head -15")


# ───────────────────────────────────────────────
# 主函数
# ───────────────────────────────────────────────
def main():
    filter_jupyter_args()

    parser = argparse.ArgumentParser(
        description='整图推理引擎 - Batch Size=128优化版',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python 整图下沉+硬件加速.py --input /home/ma-user/work/WSI/sample.svs
  python 整图下沉+硬件加速.py --input /home/ma-user/work/WSI/ --output ./results
        """
    )

    parser.add_argument('--input', type=str, default=DEFAULT_INPUT_DIR,
                        help=f'输入WSI文件或目录 (默认: {DEFAULT_INPUT_DIR})')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT_DIR,
                        help=f'输出目录 (默认: {DEFAULT_OUTPUT_DIR})')
    parser.add_argument('--model', type=str, default=None,
                        help='OM模型路径 (默认自动查找)')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda', 'npu'], default='npu',
                        help='推理设备 (默认: npu)')
    parser.add_argument('--num_streams', type=int, default=8,
                        help='推理流数量 (默认: 8)')
    parser.add_argument('--tissue_threshold', type=float, default=0.03,
                        help='组织检测阈值 (默认: 0.03)')

    args = parser.parse_args()

    DEFAULT_CONFIG['num_streams'] = args.num_streams
    DEFAULT_CONFIG['tissue_threshold'] = args.tissue_threshold

    print("=" * 60)
    print("🚀 整图推理引擎 (Batch Size=128优化版)")
    print("=" * 60)
    print(f"  输入路径: {args.input}")
    print(f"  推理设备: {args.device}")
    print(f"  输出目录: {args.output}")
    print(f"  推理流数: {args.num_streams}")
    print("=" * 60)

    if not os.path.exists(args.input):
        print(f"\n❌ 输入路径不存在: {args.input}")
        return 1

    if args.model:
        model_path = args.model
    else:
        model_path = find_best_om_model()

    if not model_path or not os.path.exists(model_path):
        print(f"\n❌ 未找到OM模型")
        print(f"   请确保以下目录存在模型文件:")
        print(f"   /home/ma-user/work/quantized_output/model_bs128.om")
        return 1

    size_mb = os.path.getsize(model_path) / 1024 / 1024
    print(f"\n✅ 使用模型: {model_path} ({size_mb:.1f} MB)")

    import re
    match = re.search(r'bs(\d+)', os.path.basename(model_path))
    batch_size = int(match.group(1)) if match else 128
    print(f"   模型Batch Size: {batch_size}")

    wsi_files = find_wsi_files(args.input)
    if not wsi_files:
        print(f"\n❌ 未找到WSI文件: {args.input}")
        return 1

    print(f"\n✅ 找到 {len(wsi_files)} 个WSI文件:")
    for i, f in enumerate(wsi_files[:10]):
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"   [{i + 1}] {os.path.basename(f)} ({size_mb:.1f} MB)")
    if len(wsi_files) > 10:
        print(f"   ... 还有 {len(wsi_files) - 10} 个文件")

    if args.device == 'npu':
        check_npu_status()

    print(f"\n📦 初始化推理器...")
    inferencer = MultiStreamInferencer(
        model_path=model_path,
        batch_size=batch_size,
        num_streams=args.num_streams,
        device=args.device,
    )

    if not inferencer.load():
        print("\n❌ 模型加载失败")
        return 1

    processor = OptimizedPipelineProcessor(inferencer)
    all_timings = []
    os.makedirs(args.output, exist_ok=True)

    for idx, wsi_path in enumerate(wsi_files):
        print(f"\n{'#' * 60}")
        print(f"# 进度: {idx + 1}/{len(wsi_files)}")
        print(f"# 文件: {os.path.basename(wsi_path)}")
        print(f"{'#' * 60}")
        try:
            results, elapsed = processor.process(wsi_path, args.output)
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

    if all_timings:
        total_time = sum(t['elapsed'] for t in all_timings)
        total_patches = sum(t['patches'] for t in all_timings)
        avg_fps = total_patches / max(total_time, 0.001)

        print(f"\n{'=' * 60}")
        print(f"📊 处理完成 - 汇总")
        print(f"{'=' * 60}")
        print(f"  处理文件: {len(all_timings)}")
        print(f"  总耗时  : {total_time:.1f}s")
        print(f"  总Patch : {total_patches}")
        print(f"  平均FPS : {avg_fps:.1f}")

        summary_path = os.path.join(args.output, "summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump({
                'total_files': len(all_timings),
                'total_time_s': round(total_time, 2),
                'total_patches': total_patches,
                'avg_fps': round(avg_fps, 1),
                'details': all_timings,
                'config': {'batch_size': batch_size, 'model': model_path},
                'timestamp': datetime.now().isoformat(),
            }, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 汇总已保存: {summary_path}")

    print(f"\n🏁 完成!")
    return 0


if __name__ == '__main__':
    exit(main())