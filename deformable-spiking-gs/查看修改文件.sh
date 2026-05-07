#!/bin/bash
# 查看项目中所有修改和新增的文件

echo "=========================================="
echo "项目修改文件清单"
echo "=========================================="
echo ""

cd "$(dirname "$0")"

echo "【核心修改文件】"
echo "----------------------------------------"
echo ""
echo "1. Spiking GS集成相关："
echo "   ⭐ utils/spiking_neuron.py (新增)"
echo "   ⭐ scene/gaussian_model.py (修改)"
echo "   ⭐ train.py (修改)"
echo ""
echo "2. 实验评估框架："
echo "   ⭐ compare_experiments.py (修改)"
echo "   ⭐ evaluate_models.py (修改)"
echo "   ⭐ evaluate_spiking_gs_standalone.py (新增)"
echo ""
echo "3. 数据集准备："
echo "   ⭐ prepare_dtu_dataset.py (修改)"
echo ""
echo "4. 工具脚本："
echo "   ⭐ utils/geometry_metrics.py (修改)"
echo "   ⭐ 修复环境问题.sh (新增)"
echo "   ⭐ 快速运行实验.sh (新增)"
echo ""
echo "5. 原始版本修复："
echo "   ⭐ Deformable-3D-Gaussians_old/gaussian_renderer/__init__.py (修改)"
echo ""
echo "6. 文档文件："
echo "   ⭐ 项目总结报告.md (新增)"
echo "   ⭐ 项目进展报告填写内容.md (新增)"
echo "   ⭐ 项目技术与成果总结.md (新增)"
echo "   ⭐ 重新运行实验步骤.md (新增)"
echo "   ⭐ 环境配置说明.md (新增)"
echo "   ⭐ .gitignore (修改)"
echo ""

echo "=========================================="
echo "使用Git查看修改详情"
echo "=========================================="
echo ""

# 尝试使用Git查看修改
if [ -d ".git" ]; then
    echo "【Git状态】"
    git status --short 2>/dev/null | head -30 || echo "Git状态查看失败（可能是子模块配置问题）"
    echo ""
    
    echo "【修改的文件】"
    git diff --name-only 2>/dev/null | head -20 || echo "无法查看Git diff"
    echo ""
    
    echo "【新增的文件】"
    git ls-files --others --exclude-standard 2>/dev/null | head -20 || echo "无法查看未跟踪文件"
else
    echo "⚠️  当前目录不是Git仓库"
fi

echo ""
echo "=========================================="
echo "按修改时间排序的文件"
echo "=========================================="
echo ""

echo "【最近修改的Python文件】"
find . -name "*.py" -type f ! -path "./submodules/*" ! -path "./__pycache__/*" ! -path "./.git/*" -exec ls -lt {} + 2>/dev/null | head -15 | awk '{printf "   %-50s %s %s %s\n", $9, $6, $7, $8}'

echo ""
echo "【最近修改的文档文件】"
find . -name "*.md" -type f ! -path "./.git/*" -exec ls -lt {} + 2>/dev/null | head -10 | awk '{printf "   %-50s %s %s %s\n", $9, $6, $7, $8}'

echo ""
echo "【最近修改的脚本文件】"
find . -name "*.sh" -type f ! -path "./.git/*" -exec ls -lt {} + 2>/dev/null | head -10 | awk '{printf "   %-50s %s %s %s\n", $9, $6, $7, $8}'

echo ""
echo "=========================================="
echo "查看具体文件的修改内容"
echo "=========================================="
echo ""
echo "使用以下命令查看具体修改："
echo ""
echo "  git diff <文件名>              # 查看文件修改内容"
echo "  git diff --stat               # 查看修改统计"
echo "  git log --oneline <文件名>    # 查看文件提交历史"
echo ""


