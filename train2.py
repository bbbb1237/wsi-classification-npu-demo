import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import timm
import os
from PIL import Image
import time
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
from collections import defaultdict
import multiprocessing as mp
import psutil
import pickle


def check_npu_available():
    """检查NPU可用性"""
    try:
        import torch_npu
        torch.npu.set_compile_mode(jit_compile=False)
        return True
    except ImportError:
        return False


# 设置设备
if check_npu_available():
    import torch_npu

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    print(f"✅ 使用昇腾NPU设备: {device}")
else:
    device = torch.device("cpu")
    print(f"⚠️ 未检测到昇腾NPU，使用CPU设备: {device}")

print("🎯 BACH乳腺癌分类系统 - 内存优化版")
print("=" * 60)

# ========== 关键：内存优化配置 ==========
CONFIG = {
    # UNI模型架构参数
    "architecture": "vit_large_patch16_224",
    "patch_size": 64,
    "img_size": 224,
    "init_values": 1e-5,
    "num_features": 1024,
    "dynamic_img_size": False,  # 关键：禁用动态图像尺寸以节省内存

    # 分层特征配置
    "layer_indices": [8, 16, 23],
    "layer_weights": [0.2, 0.2, 0.3, 0.3],
    "fusion_dim": 3072,

    # 数据预处理
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],

    # ========== 关键：内存优化的训练参数 ==========
    "batch_size": 12,  # 极度减小batch size
    "gradient_accumulation_steps": 2,  # 梯度累积
    "epochs": 120,
    "unfreeze_layers": 4,  # 减少解冻层

    # 差分学习率 - 保守配置
    "backbone_lr": 2e-6,
    "shallow_lr": 8e-6,
    "middle_lr": 1.5e-5,
    "deep_lr": 3e-5,
    "fusion_lr": 5e-5,

    # 正则化
    "dropout_rate": 0.35,
    "weight_decay": 1e-4,
    "label_smoothing": 0.05,

    # ========== 关键：内存优化的数据加载 ==========
    "num_workers": 2,  # 大幅减少workers
    "pin_memory": False,  # NPU上禁用pin_memory
    "prefetch_factor": 1,  # 减少预加载
    "persistent_workers": False,  # 禁用持久workers

    # 早停参数
    "patience": 20,
    "min_delta": 0.001,

    # 学习率调度
    "use_scheduler": True,
    "scheduler_type": "cosine",
    "warmup_epochs": 3,
    "min_lr": 1e-7,

    # 资源监控
    "monitor_interval": 20,
    "log_interval": 5,

    # ========== 关键：混合精度和内存优化 ==========
    "use_amp": False,  # NPU上禁用混合精度以避免数值问题
    "use_gradient_checkpoint": True,  # 启用梯度检查点
    "empty_cache_every_n_batches": 5,  # 每N个batch清空缓存
}

MODEL_PATH = "/home/ma-user/work/pytorch_model.bin"
PATCH_DIR = "/home/ma-user/work/patches_v2"
OUTPUT_DIR = "/home/ma-user/work/output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"📁 模型路径: {MODEL_PATH}")
print(f"📁 Patch数据路径: {PATCH_DIR}")
print(f"📁 输出路径: {OUTPUT_DIR}")
print(f"🧠 Batch Size: {CONFIG['batch_size']}")
print(f"🎯 梯度累积步数: {CONFIG['gradient_accumulation_steps']}")
print(f"📦 数据加载Workers: {CONFIG['num_workers']}")
print(f"🛡️  梯度检查点: {CONFIG['use_gradient_checkpoint']}")

warnings.filterwarnings('ignore')


class OptimizedWSIDataset(Dataset):
    """优化的数据集 - 减少内存占用"""

    def __init__(self, patches, labels, mode='train'):
        self.patches = patches
        self.labels = labels
        self.mode = mode
        self.transform = self._get_transform(mode)

        self.class_to_idx = {'Normal': 0, 'Benign': 1, 'InSitu': 2, 'Invasive': 3}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        print(f"📊 {mode}数据集: {len(self.patches)} 张图像")

        class_counts = defaultdict(int)
        for label in self.labels:
            class_counts[self.idx_to_class[label]] += 1
        print(f"📊 {mode}类别分布:")
        for cls, count in class_counts.items():
            print(f"   {cls}: {count} 张")

    def _get_transform(self, mode):
        """轻量级数据增强"""
        if mode == 'train':
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=CONFIG["mean"], std=CONFIG["std"])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=CONFIG["mean"], std=CONFIG["std"])
            ])

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch_info = self.patches[idx]
        label = self.labels[idx]

        try:
            if isinstance(patch_info, dict):
                try:
                    import openslide
                    svs_path = patch_info['wsi_path']
                    level = patch_info['level']
                    x = patch_info['x']
                    y = patch_info['y']
                    size = patch_info['size']

                    slide = openslide.OpenSlide(svs_path)
                    patch = slide.read_region((x, y), level, (size, size))
                    img = Image.fromarray(np.array(patch)[..., 0:3])
                    slide.close()
                except Exception as e:
                    img = Image.new('RGB', (224, 224), color='gray')
            else:
                img = Image.open(patch_info).convert('RGB')

            if img.mode != 'RGB':
                img = img.convert('RGB')

            return self.transform(img), label

        except Exception as e:
            img = Image.new('RGB', (224, 224), color='black')
            return self.transform(img), label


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
                self._get_hook_fn(idx)
            )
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
    """优化的金字塔模型"""

    def __init__(self, num_classes=4):
        super().__init__()

        # 创建backbone
        self.backbone = timm.create_model(
            CONFIG["architecture"],
            pretrained=False,
            init_values=CONFIG["init_values"],
            num_classes=0,
            dynamic_img_size=CONFIG["dynamic_img_size"]
        )

        # 加载预训练权重
        if os.path.exists(MODEL_PATH):
            try:
                state_dict = torch.load(MODEL_PATH, map_location="cpu")
                self.backbone.load_state_dict(state_dict, strict=True)
                print(f"✅ 预训练权重加载成功!")
            except Exception as e:
                print(f"⚠️ 加载预训练权重失败: {e}")
        else:
            print(f"❌ 预训练文件不存在: {MODEL_PATH}")

        # 冻结层
        self._setup_finetuning(CONFIG["unfreeze_layers"])

        # 特征提取器
        self.feature_extractor = PyramidFeatureExtractor(
            self.backbone,
            CONFIG["layer_indices"]
        )

        # 简化的分类器 - 减少参数
        dropout = CONFIG["dropout_rate"]

        self.shallow_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(CONFIG["num_features"], 128),  # 减少中间维度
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

        self._print_trainable_params()

    def _setup_finetuning(self, unfreeze_layers):
        for param in self.backbone.parameters():
            param.requires_grad = False

        if hasattr(self.backbone, 'blocks'):
            total_blocks = len(self.backbone.blocks)
            layers_to_unfreeze = min(unfreeze_layers, total_blocks)
            print(f"🔓 解冻最后 {layers_to_unfreeze} 个blocks")

            for i in range(total_blocks - layers_to_unfreeze, total_blocks):
                for param in self.backbone.blocks[i].parameters():
                    param.requires_grad = True

    def _print_trainable_params(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"📊 可训练参数: {trainable_params:,}/{total_params:,}")

    def forward(self, x):
        features = self.feature_extractor(x)

        shallow_out = self.shallow_classifier(features['shallow'])
        middle_out = self.middle_classifier(features['middle'])
        deep_out = self.deep_classifier(features['deep'])
        fusion_out = self.pyramid_fusion_classifier(features['fused'])

        return {
            'shallow': shallow_out,
            'middle': middle_out,
            'deep': deep_out,
            'fusion': fusion_out
        }


class OptimizedModelTrainer:
    """优化的训练器"""

    def __init__(self, device='npu:0'):
        self.device = device

    def load_datasets(self):
        """加载数据集"""
        print("\n" + "=" * 50)
        print("📦 加载数据集")
        print("=" * 50)

        dataset_path = os.path.join(PATCH_DIR, 'final_datasets_v2.pkl')

        if not os.path.exists(dataset_path):
            print(f"❌ 数据集不存在: {dataset_path}")
            return None, None, None

        with open(dataset_path, 'rb') as f:
            datasets = pickle.load(f)

        train_dataset = OptimizedWSIDataset(
            datasets['train']['patches'],
            datasets['train']['labels'],
            mode='train'
        )

        val_dataset = OptimizedWSIDataset(
            datasets['val']['patches'],
            datasets['val']['labels'],
            mode='val'
        )

        test_dataset = OptimizedWSIDataset(
            datasets['test']['patches'],
            datasets['test']['labels'],
            mode='test'
        )

        print(f"\n📊 数据集统计:")
        print(f"   训练集: {len(train_dataset)} 张")
        print(f"   验证集: {len(val_dataset)} 张")
        print(f"   测试集: {len(test_dataset)} 张")

        return train_dataset, val_dataset, test_dataset

    def train_model(self, train_dataset, val_dataset, test_dataset):
        """训练模型"""
        print("\n" + "=" * 50)
        print("🚀 开始内存优化训练")
        print("=" * 50)

        # ========== 关键：数据加载优化 ==========
        loader_kwargs = {
            'batch_size': CONFIG["batch_size"],
            'num_workers': CONFIG["num_workers"],
            'pin_memory': CONFIG["pin_memory"],
            'prefetch_factor': CONFIG["prefetch_factor"],
            'persistent_workers': CONFIG["persistent_workers"]
        }

        train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
        test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

        print(f"📦 数据加载器配置:")
        print(f"   Batch Size: {CONFIG['batch_size']}")
        print(f"   Workers: {CONFIG['num_workers']}")
        print(f"   Pin Memory: {CONFIG['pin_memory']}")

        # 创建模型
        model = OptimizedPyramidModel(num_classes=4)
        model = model.to(self.device)

        # ========== 关键：梯度检查点 ==========
        if CONFIG["use_gradient_checkpoint"]:
            print("🔧 启用梯度检查点...")
            for block in model.backbone.blocks:
                block.gradient_checkpointing = True

        # 优化器
        optimizer = optim.AdamW([
            {'params': model.backbone.parameters(), 'lr': CONFIG["backbone_lr"],
             'weight_decay': CONFIG["weight_decay"]},
            {'params': model.shallow_classifier.parameters(), 'lr': CONFIG["shallow_lr"],
             'weight_decay': CONFIG["weight_decay"]},
            {'params': model.middle_classifier.parameters(), 'lr': CONFIG["middle_lr"],
             'weight_decay': CONFIG["weight_decay"]},
            {'params': model.deep_classifier.parameters(), 'lr': CONFIG["deep_lr"],
             'weight_decay': CONFIG["weight_decay"]},
            {'params': model.pyramid_fusion_classifier.parameters(), 'lr': CONFIG["fusion_lr"],
             'weight_decay': CONFIG["weight_decay"]}
        ])

        # 学习率调度器
        scheduler = None
        if CONFIG["use_scheduler"]:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=CONFIG["epochs"], eta_min=CONFIG["min_lr"]
            )

        # 损失函数
        criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])

        best_accuracy = 0
        best_model_state = None
        train_losses = []
        val_accuracies = []

        epochs_no_improve = 0
        early_stop = False

        print("\n🎯 开始训练循环...\n")

        for epoch in range(CONFIG["epochs"]):
            if early_stop:
                print(f"\n⏹️ 早停触发！停止训练")
                break

            # 训练阶段
            model.train()
            epoch_loss = 0
            train_correct = 0
            train_total = 0

            start_time = time.time()

            # ========== 关键：梯度累积 ==========
            accumulation_steps = CONFIG["gradient_accumulation_steps"]

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                # 前向传播
                outputs = model(inputs)

                # 计算损失
                loss = (
                               CONFIG["layer_weights"][0] * criterion(outputs['shallow'], targets) +
                               CONFIG["layer_weights"][1] * criterion(outputs['middle'], targets) +
                               CONFIG["layer_weights"][2] * criterion(outputs['deep'], targets) +
                               CONFIG["layer_weights"][3] * criterion(outputs['fusion'], targets)
                       ) / accumulation_steps

                # 反向传播
                loss.backward()

                # 累积梯度
                if (batch_idx + 1) % accumulation_steps == 0:
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                    # ========== 关键：定期清空缓存 ==========
                    if (batch_idx + 1) % (accumulation_steps * CONFIG["empty_cache_every_n_batches"]) == 0:
                        if device.type == 'npu':
                            torch.npu.empty_cache()

                epoch_loss += loss.item() * accumulation_steps

                # 计算准确率
                _, predicted = outputs['fusion'].max(1)
                train_correct += (predicted == targets).sum().item()
                train_total += targets.size(0)

                # 释放内存
                del inputs, targets, outputs, loss

                if batch_idx % 5 == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    print(f"  📦 Epoch {epoch + 1}, Batch {batch_idx}/{len(train_loader)}, LR: {current_lr:.2e}")

            train_accuracy = 100. * train_correct / train_total
            train_loss_avg = epoch_loss / len(train_loader)
            train_time = time.time() - start_time

            train_losses.append(train_loss_avg)

            # 验证阶段
            val_accuracy = self.evaluate(model, val_loader)
            val_accuracies.append(val_accuracy)

            current_lr = optimizer.param_groups[0]['lr']

            # 学习率调度
            if scheduler:
                scheduler.step()

            # 早停逻辑
            if val_accuracy > best_accuracy + CONFIG["min_delta"]:
                best_accuracy = val_accuracy
                best_model_state = model.state_dict().copy()
                epochs_no_improve = 0
                print(f'💾 新最佳模型! 验证准确率: {val_accuracy:.2f}%')

                model_save_path = os.path.join(OUTPUT_DIR, 'best_model_v2.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'accuracy': val_accuracy,
                    'train_loss': train_loss_avg,
                    'config': CONFIG,
                }, model_save_path)
            else:
                epochs_no_improve += 1

            print(f'📅 Epoch {epoch + 1:3d}: Loss {train_loss_avg:.4f}, '
                  f'Train {train_accuracy:6.2f}%, Val {val_accuracy:6.2f}%, '
                  f'Time {train_time:5.1f}s, LR {current_lr:.2e}')

            # 早停检查
            if epochs_no_improve >= CONFIG["patience"]:
                print(f"⏹️ 早停触发！验证准确率连续{CONFIG['patience']}个epoch未提升")
                early_stop = True

            # 清空缓存
            if device.type == 'npu':
                torch.npu.empty_cache()

        # 加载最佳模型
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # 最终评估
        print("\n" + "=" * 40)
        print("🔍 最终评估")
        print("=" * 40)

        final_val_accuracy = self.evaluate(model, val_loader)
        final_test_accuracy = self.evaluate(model, test_loader)

        test_report = self.detailed_evaluate(model, test_loader, train_dataset.idx_to_class)

        print(f"\n🎉 训练完成!")
        print(f"🏆 最佳验证准确率: {best_accuracy:.2f}%")
        print(f"🎯 最终验证准确率: {final_val_accuracy:.2f}%")
        print(f"🧪 测试集准确率: {final_test_accuracy:.2f}%")

        # 保存结果
        results = {
            'best_val_accuracy': best_accuracy,
            'final_val_accuracy': final_val_accuracy,
            'test_accuracy': final_test_accuracy,
            'train_losses': train_losses,
            'val_accuracies': val_accuracies,
            'test_report': test_report,
            'config': CONFIG
        }

        results_path = os.path.join(OUTPUT_DIR, 'training_results_v2.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        return model, best_accuracy, final_val_accuracy, final_test_accuracy, test_report

    def evaluate(self, model, dataloader):
        """评估模型"""
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs)
                _, predicted = outputs['fusion'].max(1)

                correct += (predicted == targets).sum().item()
                total += targets.size(0)

                del inputs, targets, outputs

                # 定期清空缓存
                if device.type == 'npu':
                    torch.npu.empty_cache()

        return 100. * correct / total if total > 0 else 0.0

    def detailed_evaluate(self, model, dataloader, class_names):
        """详细评估"""
        model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs)
                _, predicted = outputs['fusion'].max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

                del inputs, targets, outputs

        report = classification_report(
            all_targets, all_preds,
            target_names=[class_names[i] for i in range(len(class_names))],
            output_dict=True
        )

        print("\n📋 测试集分类报告:")
        print(classification_report(
            all_targets, all_preds,
            target_names=[class_names[i] for i in range(len(class_names))]
        ))

        cm = confusion_matrix(all_targets, all_preds)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=[class_names[i] for i in range(len(class_names))],
                    yticklabels=[class_names[i] for i in range(len(class_names))])
        plt.title('混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()

        cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix_v2.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"📊 混淆矩阵已保存")

        return report


def main():
    """主函数"""

    dataset_path = os.path.join(PATCH_DIR, 'final_datasets_v2.pkl')
    if not os.path.exists(dataset_path):
        print(f"❌ 数据集不存在: {dataset_path}")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型不存在: {MODEL_PATH}")
        return

    # 保存配置
    config_path = os.path.join(OUTPUT_DIR, 'training_config_v2.json')
    with open(config_path, 'w') as f:
        json.dump(CONFIG, f, indent=2)

    trainer = OptimizedModelTrainer(device)

    try:
        train_dataset, val_dataset, test_dataset = trainer.load_datasets()

        if train_dataset is None:
            print("❌ 数据集加载失败")
            return

        model, best_val_acc, final_val_acc, test_acc, test_report = trainer.train_model(
            train_dataset, val_dataset, test_dataset
        )

        print("\n" + "=" * 60)
        print("🏆 BACH分类系统 - 内存优化版训练完成")
        print("=" * 60)
        print(f"📊 最终性能:")
        print(f"   最佳验证准确率: {best_val_acc:.2f}%")
        print(f"   最终验证准确率: {final_val_acc:.2f}%")
        print(f"   测试集准确率: {test_acc:.2f}%")

        print(f"\n📁 输出文件:")
        print(f"   - 最佳模型: best_model_v2.pth")
        print(f"   - 训练结果: training_results_v2.json")
        print(f"   - 训练配置: training_config_v2.json")
        print(f"   - 混淆矩阵: confusion_matrix_v2.png")

    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 清空缓存
        if device.type == 'npu':
            torch.npu.empty_cache()


if __name__ == "__main__":
    main()