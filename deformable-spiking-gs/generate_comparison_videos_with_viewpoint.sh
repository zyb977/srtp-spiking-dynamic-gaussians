#!/bin/bash

# 生成带视角变化的对比视频脚本
# 使用 interpolate_all 模式：同时插值时间和视角

ITERATION=20000
DATASET_PATH="data/D-NeRF/hook"

echo "=========================================="
echo "生成带视角变化的连续对比视频"
echo "=========================================="
echo "说明：使用 interpolate_all 模式，同时插值时间和视角"
echo "     视角围绕场景旋转，时间从 t=0 到 t=1 连续变化"
echo ""

# 1. 生成你的版本的时间+视角插值视频
echo ">>> 1. 生成你的版本的时间+视角插值视频..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians
python render.py -m output/D-NeRF_hook_modified -s "$DATASET_PATH" \
    --iteration $ITERATION --mode all --is_blender --is_6dof --skip_train 2>&1 | tail -3

YOUR_VIDEO="/media/zyb/resource/SRTP/Deformable-3D-Gaussians/output/D-NeRF_hook_modified/test/interpolate_all_${ITERATION}/renders/video.mp4"

# 2. 生成原始版本的时间+视角插值视频
echo ""
echo ">>> 2. 生成原始版本的时间+视角插值视频..."
cd /media/zyb/resource/SRTP/Deformable-3D-Gaussians_old
python render.py -m output/D-NeRF_hook_original -s "$DATASET_PATH" \
    --iteration $ITERATION --mode all --is_blender --is_6dof --skip_train 2>&1 | tail -3

ORIGINAL_VIDEO="/media/zyb/resource/SRTP/Deformable-3D-Gaussians_old/output/D-NeRF_hook_original/test/interpolate_all_${ITERATION}/renders/video.mp4"

# 3. 创建输出目录
OUTPUT_DIR="/media/zyb/resource/SRTP/Deformable-3D-Gaussians/output/comparison_videos"
mkdir -p "$OUTPUT_DIR"

# 4. 复制单独的视频
echo ""
echo ">>> 3. 复制单独的视频..."
if [ -f "$YOUR_VIDEO" ]; then
    cp "$YOUR_VIDEO" "$OUTPUT_DIR/your_version_with_viewpoint.mp4"
    echo "✅ 你的版本视频已复制: $OUTPUT_DIR/your_version_with_viewpoint.mp4"
else
    echo "❌ 你的版本视频生成失败"
fi

if [ -f "$ORIGINAL_VIDEO" ]; then
    cp "$ORIGINAL_VIDEO" "$OUTPUT_DIR/original_version_with_viewpoint.mp4"
    echo "✅ 原始版本视频已复制: $OUTPUT_DIR/original_version_with_viewpoint.mp4"
else
    echo "❌ 原始版本视频生成失败"
fi

# 5. 生成并排对比视频（你的版本 | 原始版本）
echo ""
echo ">>> 4. 生成并排对比视频（你的版本 | 原始版本）..."
if [ -f "$YOUR_VIDEO" ] && [ -f "$ORIGINAL_VIDEO" ]; then
    ffmpeg -y -i "$YOUR_VIDEO" -i "$ORIGINAL_VIDEO" \
        -filter_complex '[0:v][1:v]hstack=inputs=2[v]' \
        -map '[v]' -c:v libx264 -pix_fmt yuv420p -crf 18 \
        "$OUTPUT_DIR/comparison_your_vs_original_with_viewpoint.mp4" 2>&1 | grep -E "frame=|error|Error|Duration" || echo "✅ 两路并排对比视频生成完成"
fi

echo ""
echo "=========================================="
echo "完成！带视角变化的对比视频已保存到: $OUTPUT_DIR"
echo "=========================================="
echo ""
echo "生成的视频："
ls -lh "$OUTPUT_DIR"/*with_viewpoint*.mp4 2>/dev/null | awk '{print "  - " $9 " (" $5 ")"}'
if [ -f "$OUTPUT_DIR/gt_continuous.mp4" ]; then
    ls -lh "$OUTPUT_DIR/gt_continuous.mp4" | awk '{print "  - " $9 " (" $5 ")"}'
fi
echo ""
echo "说明："
echo "  - your_version_with_viewpoint.mp4: 你的版本（视角+时间插值，150帧连续）"
echo "  - original_version_with_viewpoint.mp4: 原始版本（视角+时间插值，150帧连续）"
echo "  - comparison_your_vs_original_with_viewpoint.mp4: 并排对比（你的版本 | 原始版本）"
echo ""

