#!/bin/bash

# med_vqgan 环境设置脚本
# 创建名为 vqgan 的 conda 环境并安装所有依赖

echo "=== 设置 med_vqgan 环境 ==="

# 检查 conda 是否可用
if ! command -v conda &> /dev/null; then
    echo "错误: 未找到 conda，请先安装 Anaconda 或 Miniconda"
    exit 1
fi

# 检查 requirements.txt 是否存在
if [ ! -f "requirements.txt" ]; then
    echo "错误: 未找到 requirements.txt 文件"
    exit 1
fi

# 创建 conda 环境
echo "创建 conda 环境: vqgan"
conda create -n vqgan python=3.11 -y

# 激活环境
echo "激活 vqgan 环境"
eval "$(conda shell.bash hook)"
conda activate vqgan

# 安装 PyTorch (与您当前环境相同的版本)
echo "安装 PyTorch 和相关依赖..."
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0

# 使用 requirements.txt 安装其他依赖包
echo "使用 requirements.txt 安装其他Python依赖包..."
pip install -r requirements.txt

# 安装开发工具
pip install jupyter
pip install ipython

# 验证安装
echo "验证安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torchvision; print(f'TorchVision版本: {torchvision.__version__}')"
python -c "import numpy; print(f'NumPy版本: {numpy.__version__}')"

echo "=== 环境设置完成 ==="
echo "使用以下命令激活环境:"
echo "conda activate vqgan"
echo ""
echo "环境位置: $(conda info --envs | grep vqgan | awk '{print $2}')"
