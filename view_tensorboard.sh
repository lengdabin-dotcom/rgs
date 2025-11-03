#!/bin/bash

# TensorBoard 快速启动脚本

if [ -z "$1" ]; then
    echo "用法: ./view_tensorboard.sh <输出路径> [端口号]"
    echo "示例: ./view_tensorboard.sh output/my_experiment 6006"
    echo ""
    echo "如果要比较多个实验，使用:"
    echo "./view_tensorboard.sh \"exp1:output/exp1,exp2:output/exp2\" 6006"
    exit 1
fi

LOGDIR=$1
PORT=${2:-6006}

echo "======================================"
echo "启动 TensorBoard"
echo "======================================"
echo "日志目录: $LOGDIR"
echo "端口: $PORT"
echo "======================================"
echo ""
echo "在浏览器中访问:"
echo "http://localhost:$PORT"
echo ""
echo "按 Ctrl+C 停止"
echo "======================================"
echo ""

# 检查是否包含逗号（多实验对比）
if [[ $LOGDIR == *","* ]]; then
    tensorboard --logdir_spec="$LOGDIR" --port=$PORT
else
    tensorboard --logdir="$LOGDIR" --port=$PORT
fi

