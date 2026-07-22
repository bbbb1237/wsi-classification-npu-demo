#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ICIAR 2018 BACH Challenge - 改进版数据处理管道（修正版）
主要改动：
- 修复 annotation/tissue mask 合并引起的标签偏移问题
- 增加 annotation_ratio 阈值（只有注释占比较大时才认为是 lesion）
- 更稳健的 patch 滑动范围（包含边界）
- 计算类别权重时处理 0-count 情况
- 少量清理与注释
"""
import torch
import openslide
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import os
import time
import pickle
import json
import warnings
import logging
from collections import defaultdict, Counter
import multiprocessing as mp
import random
import gc
import traceback
from functools import wraps
from datetime import datetime

# ==================== 配置部分 ====================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 设置设备（保持原样）
def check_npu_available():
    try:
        import torch_npu
        torch.npu.set_compile_mode(jit_compile=False)
        return True
    except Exception:
        return False

if check_npu_available():
    import torch_npu
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    DEVICE_NAME = "昇腾NPU (npu:0)"
else:
    device = torch.device("cpu")
    DEVICE_NAME = "CPU"

MICROSCOPY_ROOT = "/home/ma-user/work/Photos"
WSI_ROOT = "/home/ma-user/work/WSI"
OUTPUT_DIR = "/home/ma-user/work/output"
PATCH_DIR = "/home/ma-user/work/patches_v2"

CONFIG = {
    # Patch 提取
    "pyramid_levels": [0, 1, 2],
    "pyramid_patch_sizes": {0: 512, 1: 256, 2: 128},
    "pyramid_strides": {0: 384, 1: 192, 2: 96},
    "max_patches_per_level": 10000,
    "min_tissue_ratio": 0.4,
    "tissue_detection_method": "hybrid",
    "adaptive_block_size": 11,
    "min_component_area": 100,
    # annotation 判定阈值：只有当注释覆盖 >= threshold 时才把 patch 视为病变
    "annotation_threshold": 0.20,

    # 平衡与划分
    "balance_classes": True,
    "balance_strategy": "stratified",
    "normal_patch_ratio": 1.5,
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15,

    # 多进程
    "num_workers": min(8, mp.cpu_count()),
    "use_multiprocessing": True,
    "max_concurrent_wsi": min(4, mp.cpu_count()),

    "seed": SEED,
    "device": str(device),
    "save_patch_images": False,
}

CLASS_MAPPING = {
    'Normal': 0,
    'Benign': 1,
    'InSitu': 2,
    'Invasive': 3
}
IDX_TO_CLASS = {v: k for k, v in CLASS_MAPPING.items()}

# ==================== 日志 ====================
def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'processing.log')
    logger = logging.getLogger(__name__)
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

logger = setup_logging(PATCH_DIR)

# ==================== 装饰器 ====================
from functools import wraps
def timer_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        s = time.time()
        r = func(*args, **kwargs)
        elapsed = time.time() - s
        logger.info(f"⏱️  {func.__name__} 耗时: {elapsed:.2f}s")
        return r
    return wrapper

# ==================== XML 解析 & TissueDetector ====================
class OfficialXMLReader:
    @staticmethod
    def read_xml(filename):
        try:
            tree = ET.parse(filename)
            root = tree.getroot()
            try:
                regions = root[0][1].findall('Region')
            except Exception:
                logger.warning(f"无法找到标准 XML 结构: {filename}")
                return [], [], [], [], 0.467
            try:
                pixel_spacing = float(root.get('MicronsPerPixel'))
            except:
                pixel_spacing = 0.467

            labels = []
            coords = []
            lengths = []
            areas = []

            label_mapping = {
                'benign': 1, 'adenosis': 1, 'fibroadenoma': 1,
                'in situ': 2, 'dcis': 2, 'ductal': 2,
                'invasive': 3, 'invasive carcinoma': 3, 'invasive ductal': 3,
            }

            for region_idx, r in enumerate(regions):
                try:
                    area = float(r.get('AreaMicrons', 0))
                    length = float(r.get('LengthMicrons', 0))
                    try:
                        label_text = r[0][0].get('Value')
                    except:
                        try:
                            label_text = r.get('Text', '')
                        except:
                            label_text = ''
                    label_num = None
                    label_text_lower = label_text.lower()
                    for keyword, label_id in label_mapping.items():
                        if keyword in label_text_lower:
                            label_num = label_id
                            break
                    if label_num is None:
                        logger.debug(f"无法识��标签: '{label_text}'，跳过")
                        continue
                    vertices = r[1]
                    coord = []
                    for v in vertices:
                        try:
                            x = int(v.get('X'))
                            y = int(v.get('Y'))
                            coord.append([x, y])
                        except:
                            continue
                    if len(coord) >= 3:
                        coords.append(coord)
                        labels.append(label_num)  # note: 1..3
                        areas.append(area)
                        lengths.append(length)
                except Exception as e:
                    logger.debug(f"处理 Region {region_idx} 时出错: {e}")
                    continue
            return coords, labels, lengths, areas, pixel_spacing
        except Exception as e:
            logger.error(f"读取 XML 文件失败: {filename}, 错误: {e}")
            return [], [], [], [], 0.467

class ImprovedTissueDetector:
    @staticmethod
    def detect_tissue_otsu(gray_img):
        _, tissue_mask = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return tissue_mask

    @staticmethod
    def detect_tissue_adaptive(gray_img, block_size=11):
        tissue_mask = cv2.adaptiveThreshold(gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, block_size, 2)
        return tissue_mask

    @staticmethod
    def detect_tissue_hybrid(gray_img, block_size=11):
        otsu_mask = ImprovedTissueDetector.detect_tissue_otsu(gray_img)
        adaptive_mask = ImprovedTissueDetector.detect_tissue_adaptive(gray_img, block_size)
        combined_mask = cv2.bitwise_and(otsu_mask, adaptive_mask)
        return combined_mask

    @staticmethod
    def refine_tissue_mask(tissue_mask, min_component_area=100):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(tissue_mask)
        refined_mask = np.zeros_like(tissue_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
                refined_mask[labels == i] = 255
        return refined_mask

# ==================== 主处理类 ====================
class ImprovedWSIPatchExtractor:
    def __init__(self):
        self.class_to_idx = CLASS_MAPPING
        self.idx_to_class = IDX_TO_CLASS
        self.tissue_detector = ImprovedTissueDetector()
        self.xml_reader = OfficialXMLReader()
        self.start_time = time.time()

    @timer_decorator
    def extract_all_patches(self, microscopy_root, wsi_root):
        logger.info("\n" + "=" * 70)
        logger.info("🔧 开始提取所有 patches")
        logger.info("=" * 70)

        all_patches = []
        all_labels = []

        # microscopy
        logger.info("\n📁 正在提取显微镜图片...")
        microscopy_patches, microscopy_labels = self._extract_microscopy_patches(microscopy_root)
        all_patches.extend(microscopy_patches)
        all_labels.extend(microscopy_labels)

        if microscopy_patches:
            micro_counts = Counter(microscopy_labels)
            logger.info(f"✅ 显微镜图片: {len(microscopy_patches)} 张")
            for label, count in sorted(micro_counts.items()):
                logger.info(f"   - {self.idx_to_class[label]}: {count} 张")

        # WSI
        logger.info("\n🔺 正在提取 WSI patches...")
        wsi_patches, wsi_labels = self._extract_wsi_patches_parallel(wsi_root)
        all_patches.extend(wsi_patches)
        all_labels.extend(wsi_labels)

        if wsi_patches:
            wsi_counts = Counter(wsi_labels)
            logger.info(f"✅ WSI patches: {len(wsi_patches)} 张")
            for label, count in sorted(wsi_counts.items()):
                logger.info(f"   - {self.idx_to_class[label]}: {count} 张")

        logger.info(f"\n📊 总计: {len(all_patches)} 张")
        class_counts = defaultdict(int)
        for label in all_labels:
            class_counts[self.idx_to_class[label]] += 1

        logger.info("\n📊 原始类别分布:")
        for cls in sorted(class_counts.keys()):
            logger.info(f"   {cls}: {class_counts[cls]} 张")

        extraction_data = {
            'patches': all_patches,
            'labels': all_labels,
            'class_counts': dict(class_counts),
            'timestamp': datetime.now().isoformat(),
        }
        extraction_path = os.path.join(PATCH_DIR, 'extracted_patches_v2.pkl')
        with open(extraction_path, 'wb') as f:
            pickle.dump(extraction_data, f)
        logger.info(f"\n💾 原始数据已保存: {extraction_path}")

        dist_path = os.path.join(PATCH_DIR, 'raw_distribution.json')
        with open(dist_path, 'w', encoding='utf-8') as f:
            json.dump(dict(class_counts), f, ensure_ascii=False, indent=2)

        return all_patches, all_labels, extraction_data

    def _extract_microscopy_patches(self, data_root):
        patches = []
        labels = []
        if not os.path.exists(data_root):
            logger.error(f"❌ 显微镜图片路径不存在: {data_root}")
            return patches, labels
        train_dir = os.path.join(data_root, 'train')
        search_dir = train_dir if os.path.exists(train_dir) else data_root
        for class_name in sorted(self.class_to_idx.keys()):
            label = self.class_to_idx[class_name]
            class_dir = os.path.join(search_dir, class_name)
            if os.path.exists(class_dir):
                images = [f for f in os.listdir(class_dir)
                          if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]
                logger.info(f"  ✅ {class_name}: {len(images)} 张")
                for img_file in images:
                    img_path = os.path.join(class_dir, img_file)
                    patches.append(img_path)
                    labels.append(label)
        return patches, labels

    def _extract_wsi_patches_parallel(self, wsi_root):
        patches = []
        labels = []
        if not os.path.exists(wsi_root):
            logger.error(f"❌ WSI 路径不存在: {wsi_root}")
            return patches, labels
        svs_files = sorted([f for f in os.listdir(wsi_root) if f.endswith('.svs')])
        logger.info(f"  找到 {len(svs_files)} 个 WSI 文件\n")
        if not svs_files:
            return patches, labels

        tasks = []
        task_names = []
        for svs_file in svs_files:
            xml_file = svs_file.replace('.svs', '.xml')
            xml_path = os.path.join(wsi_root, xml_file)
            svs_path = os.path.join(wsi_root, svs_file)
            if not os.path.exists(xml_path):
                logger.warning(f"  ⚠️  {svs_file} 缺少 XML，跳过")
                continue
            if not os.path.exists(svs_path):
                logger.warning(f"  ⚠️  {svs_file} 不存在，跳过")
                continue
            tasks.append((svs_path, xml_path, svs_file))
            task_names.append(svs_file)

        if not tasks:
            logger.warning("  ⚠️  没有有效的 WSI 文件")
            return patches, labels

        try:
            if CONFIG["use_multiprocessing"] and len(tasks) > 1:
                logger.info(f"🚀 使用 {CONFIG['max_concurrent_wsi']} 个进程并行提取")
                with mp.Pool(processes=CONFIG["max_concurrent_wsi"]) as pool:
                    results = pool.starmap(self._extract_single_wsi_patches, tasks)
            else:
                logger.info("📍 使用单进程提取")
                results = [self._extract_single_wsi_patches(*task) for task in tasks]

            for idx, (wsi_patches, wsi_labels) in enumerate(results, 1):
                patches.extend(wsi_patches)
                labels.extend(wsi_labels)
                logger.info(f"  [{idx}/{len(tasks)}] ✅ {task_names[idx - 1]}: {len(wsi_patches)} 个 patches")

        except Exception as e:
            logger.error(f"❌ 多进程提取失败: {e}", exc_info=True)
            logger.info("📍 降级到单进程提取...")
            for idx, task in enumerate(tasks, 1):
                wsi_patches, wsi_labels = self._extract_single_wsi_patches(*task)
                patches.extend(wsi_patches)
                labels.extend(wsi_labels)
                logger.info(f"  [{idx}/{len(tasks)}] ✅ {task[2]}: {len(wsi_patches)} 个 patches")

        return patches, labels

    def _extract_single_wsi_patches(self, svs_path, xml_path, svs_name):
        patches = []
        labels = []
        scan = None
        try:
            if not os.path.isfile(svs_path):
                logger.error(f"  ❌ SVS 文件不存在: {svs_path}")
                return patches, labels
            if not os.path.isfile(xml_path):
                logger.error(f"  ❌ XML 文件不存在: {xml_path}")
                return patches, labels

            coords, xml_labels, lengths, areas, pixel_spacing = self.xml_reader.read_xml(xml_path)
            if not coords:
                logger.warning(f"  ⚠️  {svs_name}: 没有有效标注")
                return patches, labels

            scan = openslide.OpenSlide(svs_path)
            try:
                orig_w = int(scan.properties.get('aperio.OriginalWidth'))
                orig_h = int(scan.properties.get('aperio.OriginalHeight'))
            except:
                orig_w, orig_h = scan.level_dimensions[0]

            # annotation_mask: 保持值为 xml label (1..3)，0 表示无注释
            annotation_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for coord, label in zip(coords, xml_labels):
                try:
                    points = np.array(coord, dtype=np.int32)
                    cv2.fillPoly(annotation_mask, [points], int(label))  # label in 1..3
                except Exception as e:
                    logger.debug(f"  绘制多边形失败: {e}")
                    continue

            # tissue mask at a lower level then resize to original
            level = min(scan.level_count - 1, 2)
            level_dims = scan.level_dimensions[level]
            img = scan.read_region((0, 0), level, level_dims)
            img = np.array(img.convert('RGB'))
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            tissue_mask = self.tissue_detector.detect_tissue_hybrid(gray)
            tissue_mask = 255 - tissue_mask
            tissue_mask = self.tissue_detector.refine_tissue_mask(tissue_mask)
            if level > 0:
                tissue_mask = cv2.resize(tissue_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

            # patch extraction
            patch_size = 512
            stride = 384
            max_patches = 5000
            patches_extracted = 0

            # make sure we include last patch positions (use +1)
            for y in range(0, max(1, orig_h - patch_size + 1), stride):
                if patches_extracted >= max_patches:
                    break
                for x in range(0, max(1, orig_w - patch_size + 1), stride):
                    if patches_extracted >= max_patches:
                        break

                    patch_annotation = annotation_mask[y:y + patch_size, x:x + patch_size]
                    patch_tissue = tissue_mask[y:y + patch_size, x:x + patch_size]
                    patch_area = patch_size * patch_size

                    tissue_pixels = np.sum(patch_tissue > 0)
                    annotation_pixels = np.sum(patch_annotation > 0)

                    tissue_ratio = tissue_pixels / patch_area
                    annotation_ratio = annotation_pixels / patch_area

                    # skip if not enough tissue
                    if tissue_ratio < CONFIG["min_tissue_ratio"]:
                        continue

                    # decide label: if sufficient annotation -> use annotation majority; else Normal (0)
                    if annotation_ratio >= CONFIG["annotation_threshold"]:
                        unique_labels, counts = np.unique(patch_annotation[patch_annotation > 0],
                                                          return_counts=True)
                        main_label = int(unique_labels[np.argmax(counts)])  # 1..3
                        label = main_label  # keep as 1..3 (Normal=0)
                    else:
                        label = 0

                    patch_info = {
                        'wsi_path': svs_path,
                        'wsi_name': svs_name,
                        'x': int(x),
                        'y': int(y),
                        'size': patch_size,
                        'level': 0
                    }
                    patches.append(patch_info)
                    labels.append(label)
                    patches_extracted += 1

        except openslide.OpenSlideUnsupportedFormatError as e:
            logger.error(f"  ❌ {svs_name}: 不支持的文件格式 - {e}")
        except MemoryError:
            logger.error(f"  ❌ {svs_name}: 内存不足")
            gc.collect()
        except Exception as e:
            logger.error(f"  ❌ {svs_name}: 处理失败 - {e}")
            logger.debug(traceback.format_exc())
        finally:
            if scan:
                try:
                    scan.close()
                except:
                    pass
            gc.collect()

        return patches, labels

    def _compute_class_weights(self, labels):
        counts = Counter(labels)
        num_classes = len(CLASS_MAPPING)
        total = len(labels)
        weights = {}
        for cls_idx in range(num_classes):
            cnt = counts.get(cls_idx, 0)
            if cnt == 0:
                w = 0.0
            else:
                w = total / (num_classes * cnt)
            weights[self.idx_to_class[cls_idx]] = w
        # normalize to sum 1 (if sum>0)
        s = sum(weights.values())
        if s > 0:
            weights = {k: v / s for k, v in weights.items()}
        return weights

    @timer_decorator
    def balance_and_split(self, patches, labels):
        logger.info("\n" + "=" * 70)
        logger.info("⚖️  平衡采样和数据集划分")
        logger.info("=" * 70)

        # 原始分布打印
        class_counts = defaultdict(int)
        for label in labels:
            class_counts[self.idx_to_class[label]] += 1
        logger.info("\n📊 原始类别分布:")
        for cls in sorted(class_counts.keys()):
            logger.info(f"   {cls}: {class_counts[cls]}")

        # balance
        if CONFIG["balance_classes"]:
            if CONFIG["balance_strategy"] == "stratified":
                logger.info("\n🎯 使用分层平衡策略...")
                patches, labels = self._balance_stratified(patches, labels)
            else:
                logger.info("\n🎯 使用标准平衡策略...")
                patches, labels = self._balance_standard(patches, labels)

        # balanced counts
        balanced_counts = defaultdict(int)
        for label in labels:
            balanced_counts[self.idx_to_class[label]] += 1
        logger.info("\n📊 平衡后类别分布:")
        for cls in sorted(balanced_counts.keys()):
            logger.info(f"   {cls}: {balanced_counts[cls]}")

        # class weights
        class_weights = self._compute_class_weights(labels)
        logger.info("\n⚖️  类别权重（用于加权损失函数）:")
        for cls in sorted(class_weights.keys()):
            logger.info(f"   {cls}: {class_weights[cls]:.4f}")

        # split
        logger.info("\n📦 划分数据集...")
        datasets = self._split_datasets(patches, labels)
        for split_name, split_data in datasets.items():
            split_counts = Counter(split_data['labels'])
            logger.info(f"   {split_name}: {len(split_data['patches'])} 张")
            for label, count in sorted(split_counts.items()):
                logger.info(f"      - {self.idx_to_class[label]}: {count}")

        dataset_path = os.path.join(PATCH_DIR, 'final_datasets_v2.pkl')
        with open(dataset_path, 'wb') as f:
            pickle.dump(datasets, f)
        logger.info(f"\n💾 数据集已保存: {dataset_path}")

        self._save_split_indices(datasets)
        self._save_experiment_metadata(len(patches), balanced_counts, class_weights, datasets)

        return datasets, class_weights, balanced_counts

    # 以下方法保持不变（略微清理）
    def _balance_standard(self, patches, labels):
        class_counts = defaultdict(int)
        for label in labels:
            class_counts[label] += 1

        min_disease = float('inf')
        for label, count in class_counts.items():
            if self.idx_to_class[label] != 'Normal' and count < min_disease:
                min_disease = count
        if min_disease == float('inf'):
            min_disease = 0
        normal_target = int(min_disease * CONFIG["normal_patch_ratio"])
        logger.info(f"   Normal 目标: {normal_target}")
        logger.info(f"   其他类别目标: {min_disease}")

        label_patches = defaultdict(list)
        for patch, label in zip(patches, labels):
            label_patches[label].append(patch)

        balanced_patches = []
        balanced_labels = []
        for label in sorted(label_patches.keys()):
            patch_list = label_patches[label]
            cls_name = self.idx_to_class[label]
            target = normal_target if cls_name == 'Normal' else min_disease
            target = min(target, len(patch_list))
            if len(patch_list) > target and target > 0:
                sampled_indices = random.sample(range(len(patch_list)), target)
                patch_list = [patch_list[i] for i in sampled_indices]
            balanced_patches.extend(patch_list)
            balanced_labels.extend([label] * len(patch_list))
        return balanced_patches, balanced_labels

    def _balance_stratified(self, patches, labels):
        wsi_groups = defaultdict(lambda: {'patches': [], 'labels': []})
        for patch, label in zip(patches, labels):
            if isinstance(patch, dict) and 'wsi_name' in patch:
                wsi_name = patch['wsi_name']
            else:
                wsi_name = 'microscopy'
            wsi_groups[wsi_name]['patches'].append(patch)
            wsi_groups[wsi_name]['labels'].append(label)

        logger.info(f"   找到 {len(wsi_groups)} 个数据来源")
        balanced_patches = []
        balanced_labels = []
        for wsi_name, group_data in sorted(wsi_groups.items()):
            group_patches = group_data['patches']
            group_labels = group_data['labels']
            balanced_p, balanced_l = self._balance_within_group(group_patches, group_labels)
            balanced_patches.extend(balanced_p)
            balanced_labels.extend(balanced_l)
            logger.debug(f"   {wsi_name}: {len(balanced_p)} patches")
        return balanced_patches, balanced_labels

    def _balance_within_group(self, patches, labels):
        group_dict = defaultdict(list)
        for patch, label in zip(patches, labels):
            group_dict[label].append(patch)
        if not group_dict:
            return patches, labels
        min_count = min(len(v) for v in group_dict.values())
        balanced_p = []
        balanced_l = []
        for label, patch_list in group_dict.items():
            if len(patch_list) > min_count:
                sampled_indices = random.sample(range(len(patch_list)), min_count)
                patch_list = [patch_list[i] for i in sampled_indices]
            balanced_p.extend(patch_list)
            balanced_l.extend([label] * len(patch_list))
        return balanced_p, balanced_l

    def _split_datasets(self, patches, labels):
        indices = list(range(len(patches)))
        random.shuffle(indices)
        total = len(patches)
        train_size = int(CONFIG["train_ratio"] * total)
        val_size = int(CONFIG["val_ratio"] * total)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:train_size + val_size]
        test_idx = indices[train_size + val_size:]
        datasets = {
            'train': {'patches': [patches[i] for i in train_idx], 'labels': [labels[i] for i in train_idx]},
            'val': {'patches': [patches[i] for i in val_idx], 'labels': [labels[i] for i in val_idx]},
            'test': {'patches': [patches[i] for i in test_idx], 'labels': [labels[i] for i in test_idx]},
        }
        return datasets

    def _save_split_indices(self, datasets):
        for split_name, split_data in datasets.items():
            idx_path = os.path.join(PATCH_DIR, f'{split_name}_indices.txt')
            with open(idx_path, 'w', encoding='utf-8') as f:
                f.write("index\tsource\tx\ty\tlabel\tclass_name\n")
                for i, (patch, label) in enumerate(zip(split_data['patches'], split_data['labels'])):
                    class_name = self.idx_to_class[label]
                    if isinstance(patch, dict):
                        f.write(f"{i}\t{patch.get('wsi_name', 'unknown')}\t{patch.get('x', 0)}\t{patch.get('y', 0)}\t{label}\t{class_name}\n")
                    else:
                        f.write(f"{i}\t{patch}\t0\t0\t{label}\t{class_name}\n")
            logger.info(f"✅ {split_name} 索引已保存: {idx_path}")

    def _save_experiment_metadata(self, total_patches, balanced_counts, class_weights, datasets):
        splits_dist = {}
        for split_name, split_data in datasets.items():
            split_dist = defaultdict(int)
            for label in split_data['labels']:
                split_dist[self.idx_to_class[label]] += 1
            splits_dist[split_name] = dict(split_dist)

        metadata = {
            'timestamp': datetime.now().isoformat(),
            'device': DEVICE_NAME,
            'seed': CONFIG['seed'],
            'config': CONFIG,
            'total_patches': total_patches,
            'balanced_distribution': {k: v for k, v in sorted(balanced_counts.items())},
            'class_weights': {k: round(v, 4) for k, v in sorted(class_weights.items())},
            'splits_distribution': splits_dist,
            'class_mapping': self.class_to_idx,
        }
        meta_path = os.path.join(PATCH_DIR, 'experiment_metadata.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"✅ 元数据已保存: {meta_path}")

        dist_path = os.path.join(PATCH_DIR, 'balanced_distribution.json')
        with open(dist_path, 'w', encoding='utf-8') as f:
            json.dump(dict(balanced_counts), f, ensure_ascii=False, indent=2)

# ==================== main ====================
def main():
    logger.info("\n" + "=" * 70)
    logger.info("🎯 ICIAR 2018 BACH 数据处理（修正版）")
    logger.info("=" * 70)
    logger.info(f"   设备: {DEVICE_NAME}")
    logger.info(f"   随机种子: {SEED}")
    try:
        extractor = ImprovedWSIPatchExtractor()
        patches, labels, extraction_data = extractor.extract_all_patches(MICROSCOPY_ROOT, WSI_ROOT)
        if len(patches) == 0:
            logger.error("❌ 没有提取到任何 patches!")
            return
        datasets, class_weights, balanced_counts = extractor.balance_and_split(patches, labels)
        logger.info("\n" + "=" * 70)
        logger.info("🎉 数据处理完成!")
        logger.info("=" * 70)
        elapsed = time.time() - extractor.start_time
        logger.info(f"⏱️  总耗时: {elapsed / 60:.2f} 分钟")
    except Exception as e:
        logger.error(f"❌ 处理过程中出现错误: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    main()