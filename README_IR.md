# 增强版高斯点云 - RGB+IR四通道支持

本版本在原版3D Gaussian Splatting基础上增加了对红外（IR）图像的支持，能够处理RGB+IR共4通道的输入数据，输出包含RGB和IR信息的完整渲染结果。

## 主要改进

### 1. 数据加载增强
- 支持同时加载RGB和IR图像
- IR图像路径通过`--ir_images`参数指定
- 自动将RGB（3通道）和IR（1通道）拼接为4通道输入

### 2. 高斯模型扩展
- 新增`_ir_dc`参数存储红外直流分量
- IR通道采用视角无关的直流表示（不使用球面谐波）
- IR初始化为0.5，学习率与RGB相同

### 3. 渲染管线优化
- 支持4通道输出（RGB+IR）
- IR通道背景设为0（黑色）
- 曝光校正仅应用于RGB通道，IR通道保持原值

### 4. 训练流程适配
- 4通道损失计算（RGB+IR）
- Alpha遮罩仅作用于RGB通道
- 可视化时分别保存RGB和IR结果

## 数据格式要求

数据集目录结构应为：
```
data/
├── building/
│   ├── sparse/          # COLMAP重建结果
│   ├── rgb/             # RGB图像目录
│   │   ├── train/
│   │   └── test/
│   └── thermal/         # IR图像目录（与RGB图像同名）
│       ├── train/
│       └── test/
```

## 使用方法

### 训练RGB+IR模型
```bash
# 使用建筑数据集训练4通道模型（自定义输出名称）
python train.py -s data/building --images rgb --ir_images thermal --enable_ir -m output/my_building_rgb_ir

# 或使用专用的IR训练脚本（自定义输出名称）
python train_ir.py -s data/building --ir_images thermal --enable_ir -m output/building_thermal_v1

# 更多自定义输出名称示例
python train.py -s data/building --images rgb --ir_images thermal --enable_ir -m output/experiment_20241201
python train.py -s data/building --images rgb --ir_images thermal --enable_ir -m output/building_4channel_test
```

### 关键参数说明
- `--ir_images`: IR图像所在子目录名（相对于数据集根目录）
- `--enable_ir`: 启用IR模式标志
- `--images`: RGB图像目录（默认为"images"，这里指定为"rgb"）
- `-m, --model_path`: 自定义输出模型路径和名称

### 渲染测试
```bash
# 渲染训练好的模型（使用您的自定义模型名称）
python render.py -m output/my_building_rgb_ir --enable_ir
python render.py -m output/building_thermal_v1 --enable_ir
python render.py -m output/experiment_20241201 --enable_ir
```

### 结果输出
训练和渲染后会生成：
- `renders/`: RGB渲染结果
- `renders_ir/`: IR渲染结果（转换为灰度图）
- `gt/`: RGB真实图像
- `gt_ir/`: IR真实图像（转换为灰度图）

## 技术细节

### IR通道处理
1. **数据加载**: IR图像转换为单通道灰度图
2. **模型表示**: 使用直流分量，避免视角相关性
3. **渲染输出**: 第4通道为IR强度值
4. **损失计算**: RGB+IR联合优化

### 背景处理
- RGB通道：白色背景[1,1,1]或黑色背景[0,0,0]
- IR通道：恒定黑色背景[0]

### 参数学习
- IR直流分量学习率与RGB特征相同
- 支持随机背景（仅影响RGB通道）
- 曝光校正仅应用于RGB通道

## 兼容性说明

- 保持原版训练命令不变，向后兼容
- 不启用`--enable_ir`时功能与原版完全一致
- 支持原有的稀疏Adam优化器和所有高级功能

## 故障排除

### 常见问题
1. **IR图像未找到**: 检查`--ir_images`路径是否正确
2. **通道数不匹配**: 确保RGB和IR图像尺寸一致
3. **CUDA内存不足**: 减少批处理大小或图像分辨率

### 调试模式
```bash
# 启用调试模式查看详细信息
python train.py -s data/building --ir_images thermal --enable_ir --debug_from 0
```

## 性能优化建议

1. **数据预处理**: 确保RGB和IR图像已对齐
2. **内存管理**: IR增加了约25%的内存消耗
3. **训练策略**: 可先用RGB训练，再fine-tune IR通道

---

**注意**: 此版本需要对应的CUDA渲染器支持4通道输出。如遇到渲染问题，请确认diff-gaussian-rasterization版本兼容。
