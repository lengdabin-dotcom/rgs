#!/usr/bin/env python3
"""
数据归一化验证脚本
用于检查RGB和IR图像在数据加载后的归一化范围是否一致
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from utils.general_utils import PILtoTorch
import argparse

def check_image_normalization(image_path, is_infrared=False):
    """
    检查单个图像的归一化情况
    
    Args:
        image_path: 图像路径
        is_infrared: 是否为红外图像
    
    Returns:
        dict: 包含归一化统计信息的字典
    """
    try:
        # 使用PIL打开图像
        pil_image = Image.open(image_path)
        
        # 获取原始图像信息
        np_image = np.array(pil_image)
        original_dtype = np_image.dtype
        original_shape = np_image.shape
        original_min = np_image.min()
        original_max = np_image.max()
        original_mean = np_image.mean()
        
        # 使用PILtoTorch处理
        resolution = (pil_image.width, pil_image.height)
        torch_image = PILtoTorch(pil_image, resolution, is_infrared=is_infrared)
        
        # 获取归一化后的统计信息
        normalized_min = torch_image.min().item()
        normalized_max = torch_image.max().item()
        normalized_mean = torch_image.mean().item()
        normalized_std = torch_image.std().item()
        
        return {
            'path': image_path,
            'type': 'IR' if is_infrared else 'RGB',
            'original_dtype': str(original_dtype),
            'original_shape': original_shape,
            'original_range': (float(original_min), float(original_max)),
            'original_mean': float(original_mean),
            'normalized_shape': tuple(torch_image.shape),
            'normalized_range': (normalized_min, normalized_max),
            'normalized_mean': normalized_mean,
            'normalized_std': normalized_std,
            'in_valid_range': (normalized_min >= 0.0 and normalized_max <= 1.0)
        }
    except Exception as e:
        return {
            'path': image_path,
            'error': str(e)
        }

def check_dataset(data_path, rgb_dir='rgb', ir_dir='thermal', num_samples=5):
    """
    检查数据集中的RGB和IR图像归一化
    
    Args:
        data_path: 数据集根目录
        rgb_dir: RGB图像目录名
        ir_dir: IR图像目录名
        num_samples: 检查的样本数量
    """
    print("=" * 80)
    print("数据归一化验证报告")
    print("=" * 80)
    print(f"\n数据集路径: {data_path}")
    print(f"RGB目录: {rgb_dir}")
    print(f"IR目录: {ir_dir}")
    print(f"检查样本数: {num_samples}")
    print("\n" + "-" * 80)
    
    rgb_path = Path(data_path) / rgb_dir
    ir_path = Path(data_path) / ir_dir
    
    # 检查目录是否存在
    if not rgb_path.exists():
        print(f"\n❌ 错误: RGB目录不存在: {rgb_path}")
        return
    
    if not ir_path.exists():
        print(f"\n❌ 错误: IR目录不存在: {ir_path}")
        return
    
    # 查找RGB图像（可能在train或test子目录中）
    rgb_images = []
    for subdir in ['train', 'test', '']:
        search_dir = rgb_path / subdir if subdir else rgb_path
        if search_dir.exists():
            rgb_images.extend(list(search_dir.glob('*.png')) + list(search_dir.glob('*.jpg')))
    
    # 查找IR图像
    ir_images = []
    for subdir in ['train', 'test', '']:
        search_dir = ir_path / subdir if subdir else ir_path
        if search_dir.exists():
            ir_images.extend(list(search_dir.glob('*.png')) + list(search_dir.glob('*.jpg')))
    
    if not rgb_images:
        print(f"\n❌ 错误: 在{rgb_path}中未找到RGB图像")
        return
    
    if not ir_images:
        print(f"\n❌ 错误: 在{ir_path}中未找到IR图像")
        return
    
    print(f"\n找到 {len(rgb_images)} 张RGB图像")
    print(f"找到 {len(ir_images)} 张IR图像")
    
    # 限制检查的样本数
    rgb_samples = rgb_images[:num_samples]
    ir_samples = ir_images[:num_samples]
    
    print("\n" + "=" * 80)
    print("RGB图像归一化检查")
    print("=" * 80)
    
    rgb_stats = []
    for img_path in rgb_samples:
        stats = check_image_normalization(str(img_path), is_infrared=False)
        rgb_stats.append(stats)
        
        if 'error' in stats:
            print(f"\n❌ {img_path.name}: 错误 - {stats['error']}")
        else:
            print(f"\n✓ {img_path.name}")
            print(f"  原始数据类型: {stats['original_dtype']}")
            print(f"  原始形状: {stats['original_shape']}")
            print(f"  原始范围: [{stats['original_range'][0]:.2f}, {stats['original_range'][1]:.2f}]")
            print(f"  原始均值: {stats['original_mean']:.2f}")
            print(f"  归一化后形状: {stats['normalized_shape']}")
            print(f"  归一化后范围: [{stats['normalized_range'][0]:.6f}, {stats['normalized_range'][1]:.6f}]")
            print(f"  归一化后均值: {stats['normalized_mean']:.6f}")
            print(f"  归一化后标准差: {stats['normalized_std']:.6f}")
            status = "✓ 在[0,1]范围内" if stats['in_valid_range'] else "❌ 超出[0,1]范围"
            print(f"  状态: {status}")
    
    print("\n" + "=" * 80)
    print("IR图像归一化检查")
    print("=" * 80)
    
    ir_stats = []
    for img_path in ir_samples:
        stats = check_image_normalization(str(img_path), is_infrared=True)
        ir_stats.append(stats)
        
        if 'error' in stats:
            print(f"\n❌ {img_path.name}: 错误 - {stats['error']}")
        else:
            print(f"\n✓ {img_path.name}")
            print(f"  原始数据类型: {stats['original_dtype']}")
            print(f"  原始形状: {stats['original_shape']}")
            print(f"  原始范围: [{stats['original_range'][0]:.2f}, {stats['original_range'][1]:.2f}]")
            print(f"  原始均值: {stats['original_mean']:.2f}")
            print(f"  归一化后形状: {stats['normalized_shape']}")
            print(f"  归一化后范围: [{stats['normalized_range'][0]:.6f}, {stats['normalized_range'][1]:.6f}]")
            print(f"  归一化后均值: {stats['normalized_mean']:.6f}")
            print(f"  归一化后标准差: {stats['normalized_std']:.6f}")
            status = "✓ 在[0,1]范围内" if stats['in_valid_range'] else "❌ 超出[0,1]范围"
            print(f"  状态: {status}")
    
    # 汇总统计
    print("\n" + "=" * 80)
    print("汇总统计")
    print("=" * 80)
    
    rgb_valid = [s for s in rgb_stats if 'in_valid_range' in s]
    ir_valid = [s for s in ir_stats if 'in_valid_range' in s]
    
    if rgb_valid:
        rgb_means = [s['normalized_mean'] for s in rgb_valid]
        rgb_ranges = [s['normalized_range'] for s in rgb_valid]
        print(f"\nRGB图像:")
        print(f"  平均归一化均值: {np.mean(rgb_means):.6f} ± {np.std(rgb_means):.6f}")
        print(f"  归一化范围: [{min(r[0] for r in rgb_ranges):.6f}, {max(r[1] for r in rgb_ranges):.6f}]")
        all_valid_rgb = all(s['in_valid_range'] for s in rgb_valid)
        print(f"  所有图像在[0,1]范围内: {'✓ 是' if all_valid_rgb else '❌ 否'}")
    
    if ir_valid:
        ir_means = [s['normalized_mean'] for s in ir_valid]
        ir_ranges = [s['normalized_range'] for s in ir_valid]
        print(f"\nIR图像:")
        print(f"  平均归一化均值: {np.mean(ir_means):.6f} ± {np.std(ir_means):.6f}")
        print(f"  归一化范围: [{min(r[0] for r in ir_ranges):.6f}, {max(r[1] for r in ir_ranges):.6f}]")
        all_valid_ir = all(s['in_valid_range'] for s in ir_valid)
        print(f"  所有图像在[0,1]范围内: {'✓ 是' if all_valid_ir else '❌ 否'}")
    
    # 最终结论
    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    
    if rgb_valid and ir_valid:
        all_valid = all(s['in_valid_range'] for s in rgb_valid + ir_valid)
        if all_valid:
            print("\n✓ 所有RGB和IR图像都已正确归一化到[0, 1]范围")
            print("✓ 可以安全地进行训练，损失计算将基于相同的数值范围")
        else:
            print("\n❌ 警告: 部分图像的归一化范围超出[0, 1]")
            print("❌ 这可能导致训练不稳定或损失计算不准确")
            print("建议: 检查图像格式和数据预处理代码")
    
    print("\n" + "=" * 80)

def main():
    parser = argparse.ArgumentParser(description="验证RGB和IR图像的归一化")
    parser.add_argument('-s', '--source_path', type=str, required=True,
                        help='数据集根目录路径')
    parser.add_argument('--rgb_dir', type=str, default='rgb',
                        help='RGB图像目录名 (默认: rgb)')
    parser.add_argument('--ir_dir', type=str, default='thermal',
                        help='IR图像目录名 (默认: thermal)')
    parser.add_argument('-n', '--num_samples', type=int, default=5,
                        help='检查的样本数量 (默认: 5)')
    
    args = parser.parse_args()
    
    check_dataset(args.source_path, args.rgb_dir, args.ir_dir, args.num_samples)

if __name__ == "__main__":
    main()

