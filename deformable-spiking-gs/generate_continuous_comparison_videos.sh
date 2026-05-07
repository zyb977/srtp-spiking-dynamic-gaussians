#!/bin/bash

# 生成连续对比视频的脚本
# 使用时间插值模式生成连续的帧（150帧，时间从0到1连续变化）

ITERATION=20000
DATASET_PATH="data/D-NeRF/hook"

echo "=========================================="
echo "生成连续对比视频（时间插值模式）"
echo "=========================================="
echo "说明：使用固定视角，时间从 t=0 到 t=1 连续插值生成150帧"
echo ""

# 1. 生成你的版本的时间插值视频
echo ">>> 1. 生成你的版本的时间插值视频..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians
python render.py -m output/D-NeRF_hook_modified -s "$DATASET_PATH" \
    --iteration $ITERATION --mode time --is_blender --is_6dof --skip_train 2>&1 | tail -3

YOUR_VIDEO="/media/zyb/resource/SRTP/Deformable-3D-Gaussians/output/D-NeRF_hook_modified/test/interpolate_${ITERATION}/renders/video.mp4"

# 2. 生成原始版本的时间插值视频
echo ""
echo ">>> 2. 生成原始版本的时间插值视频..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians_old
python render.py -m output/D-NeRF_hook_original -s "$DATASET_PATH" \
    --iteration $ITERATION --mode time --is_blender --is_6dof --skip_train 2>&1 | tail -3

ORIGINAL_VIDEO="/media/zyb/resource/SRTP/Deformable-3D-Gaussians_old/output/D-NeRF_hook_original/test/interpolate_${ITERATION}/renders/video.mp4"

# 3. 创建输出目录
OUTPUT_DIR="/media/zyb/resource/SRTP/Deformable-3D-Gaussians/output/comparison_videos"
mkdir -p "$OUTPUT_DIR"

# 4. 复制单独的视频
echo ""
echo ">>> 3. 复制单独的视频..."
if [ -f "$YOUR_VIDEO" ]; then
    cp "$YOUR_VIDEO" "$OUTPUT_DIR/your_version_continuous.mp4"
    echo "✅ 你的版本视频已复制: $OUTPUT_DIR/your_version_continuous.mp4"
else
    echo "❌ 你的版本视频生成失败"
fi

if [ -f "$ORIGINAL_VIDEO" ]; then
    cp "$ORIGINAL_VIDEO" "$OUTPUT_DIR/original_version_continuous.mp4"
    echo "✅ 原始版本视频已复制: $OUTPUT_DIR/original_version_continuous.mp4"
else
    echo "❌ 原始版本视频生成失败"
fi

# 5. 生成并排对比视频（你的版本 | 原始版本）
echo ""
echo ">>> 4. 生成并排对比视频..."
if [ -f "$YOUR_VIDEO" ] && [ -f "$ORIGINAL_VIDEO" ]; then
    ffmpeg -y -i "$YOUR_VIDEO" -i "$ORIGINAL_VIDEO" \
        -filter_complex '[0:v][1:v]hstack=inputs=2[v]' \
        -map '[v]' -c:v libx264 -pix_fmt yuv420p -crf 18 \
        "$OUTPUT_DIR/comparison_your_vs_original_continuous.mp4" 2>&1 | grep -E "frame=|error|Error|Duration" || echo "✅ 并排对比视频生成完成"
    
    if [ -f "$OUTPUT_DIR/comparison_your_vs_original_continuous.mp4" ]; then
        echo "✅ 并排对比视频: $OUTPUT_DIR/comparison_your_vs_original_continuous.mp4"
    fi
else
    echo "⚠️  视频文件不完整，跳过并排对比视频生成"
fi

# 6. 生成 GT 视频（从训练集中提取，使用相同的视角）
echo ""
echo ">>> 5. 生成 GT 视频（从训练集提取）..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians
GT_DIR="/media/zyb/resource/SRTP/Deformable-3D-Gaussians/output/D-NeRF_hook_modified/train/ours_${ITERATION}/gt"

if [ -d "$GT_DIR" ] && [ "$(ls -A $GT_DIR/*.png 2>/dev/null)" ]; then
    # 从训练集中提取 GT 帧并生成视频
    ffmpeg -y -framerate 30 -i "$GT_DIR/%05d.png" \
        -c:v libx264 -pix_fmt yuv420p -crf 18 \
        "$OUTPUT_DIR/gt_from_training.mp4" 2>&1 | grep -E "frame=|error|Error|Duration" || echo "✅ GT 视频生成完成"
    
    if [ -f "$OUTPUT_DIR/gt_from_training.mp4" ]; then
        echo "✅ GT 视频: $OUTPUT_DIR/gt_from_training.mp4"
        echo "   注意：GT 视频使用训练集的真实帧，时间点可能不连续"
    fi
else
    echo "⚠️  GT 目录不存在，先渲染训练集..."
    python render.py -m output/D-NeRF_hook_modified -s "$DATASET_PATH" \
        --iteration $ITERATION --mode render --is_blender --is_6dof --skip_test 2>&1 | tail -3
    
    if [ -d "$GT_DIR" ] && [ "$(ls -A $GT_DIR/*.png 2>/dev/null)" ]; then
        ffmpeg -y -framerate 30 -i "$GT_DIR/%05d.png" \
            -c:v libx264 -pix_fmt yuv420p -crf 18 \
            "$OUTPUT_DIR/gt_from_training.mp4" 2>&1 | grep -E "frame=|error|Error|Duration" || echo "✅ GT 视频生成完成"
    fi
fi

echo ""
echo "=========================================="
echo "完成！连续对比视频已保存到: $OUTPUT_DIR"
echo "=========================================="
echo ""
echo "生成的视频："
ls -lh "$OUTPUT_DIR"/*.mp4 2>/dev/null | awk '{print "  - " $9 " (" $5 ")"}'
echo ""
echo "说明："
echo "  - your_version_continuous.mp4: 你的版本（150帧连续时间插值）"
echo "  - original_version_continuous.mp4: 原始版本（150帧连续时间插值）"
echo "  - comparison_your_vs_original_continuous.mp4: 并排对比（你的版本 | 原始版本）"
echo "  - gt_from_training.mp4: GT 视频（训练集的真实帧，时间点可能不连续）"
echo ""
