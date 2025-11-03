#!/usr/bin/env python3
"""
从TensorBoard日志中提取并绘制训练指标

用法:
    python plot_metrics.py <输出路径>
    python plot_metrics.py output/my_experiment
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

try:
    from tensorboard.backend.event_processing import event_accumulator
except ImportError:
    print("错误: 需要安装tensorboard")
    print("请运行: pip install tensorboard")
    sys.exit(1)


def load_tensorboard_logs(logdir):
    """从TensorBoard日志目录加载所有标量数据"""
    ea = event_accumulator.EventAccumulator(
        logdir,
        size_guidance={
            event_accumulator.SCALARS: 0,  # 加载所有标量
        }
    )
    ea.Reload()
    
    # 获取所有标签
    tags = ea.Tags()['scalars']
    
    # 加载所有数据
    data = {}
    for tag in tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = {'steps': steps, 'values': values}
    
    return data


def plot_training_curves(data, output_path):
    """绘制训练曲线"""
    # 创建图表
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. 训练损失
    ax1 = fig.add_subplot(gs[0, 0])
    if 'train/loss' in data:
        ax1.plot(data['train/loss']['steps'], data['train/loss']['values'], 'b-', linewidth=2)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.grid(True, alpha=0.3)
    
    # 2. 训练PSNR
    ax2 = fig.add_subplot(gs[0, 1])
    if 'train/psnr' in data:
        ax2.plot(data['train/psnr']['steps'], data['train/psnr']['values'], 'g-', linewidth=2, label='Train')
    if 'test/psnr' in data:
        ax2.plot(data['test/psnr']['steps'], data['test/psnr']['values'], 'r-', linewidth=2, marker='o', label='Test')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('PSNR (dB)')
    ax2.set_title('PSNR')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 训练SSIM
    ax3 = fig.add_subplot(gs[0, 2])
    if 'train/ssim' in data:
        ax3.plot(data['train/ssim']['steps'], data['train/ssim']['values'], 'g-', linewidth=2, label='Train')
    if 'test/ssim' in data:
        ax3.plot(data['test/ssim']['steps'], data['test/ssim']['values'], 'r-', linewidth=2, marker='o', label='Test')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('SSIM')
    ax3.set_title('SSIM')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. L1损失
    ax4 = fig.add_subplot(gs[1, 0])
    if 'train/l1_loss' in data:
        ax4.plot(data['train/l1_loss']['steps'], data['train/l1_loss']['values'], 'b-', linewidth=2)
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('L1 Loss')
        ax4.set_title('L1 Loss')
        ax4.grid(True, alpha=0.3)
    
    # 5. LPIPS
    ax5 = fig.add_subplot(gs[1, 1])
    if 'test/lpips' in data:
        ax5.plot(data['test/lpips']['steps'], data['test/lpips']['values'], 'r-', linewidth=2, marker='o')
        ax5.set_xlabel('Iteration')
        ax5.set_ylabel('LPIPS')
        ax5.set_title('LPIPS (Lower is Better)')
        ax5.grid(True, alpha=0.3)
    
    # 6. 点云数量
    ax6 = fig.add_subplot(gs[1, 2])
    if 'scene/total_points' in data:
        ax6.plot(data['scene/total_points']['steps'], data['scene/total_points']['values'], 'purple', linewidth=2)
        ax6.set_xlabel('Iteration')
        ax6.set_ylabel('Number of Points')
        ax6.set_title('Gaussian Point Count')
        ax6.grid(True, alpha=0.3)
    
    # 7. 深度损失
    ax7 = fig.add_subplot(gs[2, 0])
    if 'train/depth_loss' in data:
        ax7.plot(data['train/depth_loss']['steps'], data['train/depth_loss']['values'], 'orange', linewidth=2)
        ax7.set_xlabel('Iteration')
        ax7.set_ylabel('Depth Loss')
        ax7.set_title('Depth Loss')
        ax7.grid(True, alpha=0.3)
    
    # 8. 测试集 L1
    ax8 = fig.add_subplot(gs[2, 1])
    if 'test/l1_loss' in data:
        ax8.plot(data['test/l1_loss']['steps'], data['test/l1_loss']['values'], 'r-', linewidth=2, marker='o')
        ax8.set_xlabel('Iteration')
        ax8.set_ylabel('L1 Loss')
        ax8.set_title('Test L1 Loss')
        ax8.grid(True, alpha=0.3)
    
    # 9. 迭代时间
    ax9 = fig.add_subplot(gs[2, 2])
    if 'iter_time' in data:
        ax9.plot(data['iter_time']['steps'], data['iter_time']['values'], 'brown', linewidth=2, alpha=0.6)
        ax9.set_xlabel('Iteration')
        ax9.set_ylabel('Time (ms)')
        ax9.set_title('Iteration Time')
        ax9.grid(True, alpha=0.3)
    
    plt.suptitle('Training Metrics', fontsize=16, fontweight='bold')
    
    # 保存图表
    save_path = Path(output_path) / 'training_metrics.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图表已保存到: {save_path}")
    
    # 显示图表
    plt.show()


def print_final_metrics(data):
    """打印最终指标"""
    print("\n" + "="*60)
    print("最终指标")
    print("="*60)
    
    metrics = {
        'Training PSNR': 'train/psnr',
        'Test PSNR': 'test/psnr',
        'Training SSIM': 'train/ssim',
        'Test SSIM': 'test/ssim',
        'Test LPIPS': 'test/lpips',
        'Test L1': 'test/l1_loss',
        'Total Points': 'scene/total_points',
    }
    
    for name, tag in metrics.items():
        if tag in data and len(data[tag]['values']) > 0:
            final_value = data[tag]['values'][-1]
            final_step = data[tag]['steps'][-1]
            print(f"{name:20s}: {final_value:.4f} (at step {final_step})")
    
    print("="*60 + "\n")


def print_best_metrics(data):
    """打印最佳指标"""
    print("\n" + "="*60)
    print("最佳指标")
    print("="*60)
    
    # PSNR (越高越好)
    if 'test/psnr' in data:
        values = data['test/psnr']['values']
        steps = data['test/psnr']['steps']
        best_idx = np.argmax(values)
        print(f"Best Test PSNR: {values[best_idx]:.4f} (at step {steps[best_idx]})")
    
    # SSIM (越高越好)
    if 'test/ssim' in data:
        values = data['test/ssim']['values']
        steps = data['test/ssim']['steps']
        best_idx = np.argmax(values)
        print(f"Best Test SSIM: {values[best_idx]:.4f} (at step {steps[best_idx]})")
    
    # LPIPS (越低越好)
    if 'test/lpips' in data:
        values = data['test/lpips']['values']
        steps = data['test/lpips']['steps']
        best_idx = np.argmin(values)
        print(f"Best Test LPIPS: {values[best_idx]:.4f} (at step {steps[best_idx]})")
    
    # L1 (越低越好)
    if 'test/l1_loss' in data:
        values = data['test/l1_loss']['values']
        steps = data['test/l1_loss']['steps']
        best_idx = np.argmin(values)
        print(f"Best Test L1: {values[best_idx]:.4f} (at step {steps[best_idx]})")
    
    print("="*60 + "\n")


def main():
    if len(sys.argv) < 2:
        print("用法: python plot_metrics.py <输出路径>")
        print("示例: python plot_metrics.py output/my_experiment")
        sys.exit(1)
    
    logdir = sys.argv[1]
    
    if not os.path.exists(logdir):
        print(f"错误: 路径不存在: {logdir}")
        sys.exit(1)
    
    print(f"从以下路径加载TensorBoard日志: {logdir}")
    
    try:
        data = load_tensorboard_logs(logdir)
        print(f"成功加载 {len(data)} 个指标")
        
        # 打印所有可用的指标
        print("\n可用指标:")
        for tag in sorted(data.keys()):
            print(f"  - {tag} ({len(data[tag]['values'])} 个数据点)")
        
        # 打印最佳和最终指标
        print_best_metrics(data)
        print_final_metrics(data)
        
        # 绘制图表
        plot_training_curves(data, logdir)
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

