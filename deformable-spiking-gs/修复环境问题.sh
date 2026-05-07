#!/bin/bash
# 修复环境问题脚本

set -e

echo "=========================================="
echo "修复环境问题"
echo "=========================================="

# 1. 修复 Spiking GS 的数据集链接
echo ""
echo "1. 修复 Spiking GS 的数据集链接..."
cd /media/zyb/resource/SRTP/SpikingGS
rm -f data/dex_nerf/hook
mkdir -p data/dex_nerf
ln -sf /media/zyb/resource/SRTP/Deformable-3D-Gaussians/data/D-NeRF/hook data/dex_nerf/hook
echo "✅ Spiking GS 数据集链接已修复"

# 2. 修复原始版本的数据集链接
echo ""
echo "2. 修复原始版本的数据集链接..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians_old
mkdir -p data/D-NeRF
rm -f data/D-NeRF/hook
ln -sf /media/zyb/resource/SRTP/Deformable-3D-Gaussians/data/D-NeRF/hook data/D-NeRF/hook
echo "✅ 原始版本数据集链接已修复"

# 3. 验证数据集文件
echo ""
echo "3. 验证数据集文件..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians

echo "检查结合版本数据集:"
if [ -f "data/D-NeRF/hook/transforms_train.json" ]; then
    echo "  ✅ transforms_train.json 存在"
else
    echo "  ❌ transforms_train.json 不存在"
    exit 1
fi

echo "检查Spiking GS数据集链接:"
if [ -L "/media/zyb/resource/SRTP/SpikingGS/data/dex_nerf/hook" ]; then
    if [ -f "/media/zyb/resource/SRTP/SpikingGS/data/dex_nerf/hook/transforms_train.json" ]; then
        echo "  ✅ 符号链接正常，transforms_train.json 可访问"
    else
        echo "  ❌ 符号链接损坏，无法访问文件"
        exit 1
    fi
else
    echo "  ❌ 符号链接不存在"
    exit 1
fi

echo "检查原始版本数据集链接:"
if [ -L "/media/zyb/resource/SRTP/Deformable-3D-Gaussians_old/data/D-NeRF/hook" ]; then
    if [ -f "/media/zyb/resource/SRTP/Deformable-3D-Gaussians_old/data/D-NeRF/hook/transforms_train.json" ]; then
        echo "  ✅ 符号链接正常，transforms_train.json 可访问"
    else
        echo "  ❌ 符号链接损坏，无法访问文件"
        exit 1
    fi
else
    echo "  ❌ 符号链接不存在"
    exit 1
fi

# 4. 检查 PyTorch 版本（Spiking GS）
echo ""
echo "4. 检查 PyTorch 版本..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate spiking-gs-py310
PYTORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null)
echo "  Spiking GS 环境 PyTorch 版本: $PYTORCH_VERSION"
if [[ "$PYTORCH_VERSION" == "2.0.1"* ]]; then
    echo "  ⚠️  警告: PyTorch 版本是 2.0.1，Spiking GS 可能需要 2.1+"
    echo "  但这可能只是警告，不影响训练"
fi

echo ""
echo "=========================================="
echo "环境修复完成！"
echo "=========================================="
echo ""
echo "现在可以运行训练了："
echo "  python compare_experiments.py --dataset D-NeRF --scene hook --quick-test"

