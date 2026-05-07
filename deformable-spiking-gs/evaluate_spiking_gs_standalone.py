#!/usr/bin/env python3
"""
独立的 Spiking GS 评估脚本
用于避免模块导入冲突
"""
import sys
import os
from pathlib import Path

# 在导入任何其他模块之前，先设置环境
SPIKING_GS_DIR = Path("/media/zyb/resource/SRTP/SpikingGS")

# 清理所有可能冲突的模块
modules_to_remove = []
for mod_name in list(sys.modules.keys()):
    if 'diff_gaussian_rasterization' in mod_name or '_C' in mod_name:
        modules_to_remove.append(mod_name)

for mod_name in modules_to_remove:
    try:
        del sys.modules[mod_name]
    except:
        pass

# 清理 sys.path，移除可能冲突的路径（包括系统安装的包）
paths_to_remove = []
for p in sys.path:
    # 移除系统安装的 diff_gaussian_rasterization
    if 'diff_gaussian_rasterization' in p.lower() and 'site-packages' in p:
        paths_to_remove.append(p)
    # 移除 Deformable-3D-Gaussians 的路径
    if 'Deformable-3D-Gaussians' in p and 'diff' in p.lower():
        paths_to_remove.append(p)

for p in paths_to_remove:
    try:
        sys.path.remove(p)
    except:
        pass

# 确保 Spiking GS 的子模块路径在最前面
submodule_path = str(SPIKING_GS_DIR / "submodules" / "diff-gaussian-rasterization")
if submodule_path in sys.path:
    sys.path.remove(submodule_path)
sys.path.insert(0, submodule_path)

if str(SPIKING_GS_DIR) in sys.path:
    sys.path.remove(str(SPIKING_GS_DIR))
sys.path.insert(0, str(SPIKING_GS_DIR))

# 切换到 Spiking GS 目录
os.chdir(str(SPIKING_GS_DIR))

# 设置 CUDA 库路径（如果需要）
cuda_lib_path = "/usr/local/cuda-11.8/lib64"
if cuda_lib_path not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = cuda_lib_path + ":" + os.environ.get("LD_LIBRARY_PATH", "")

# 现在导入其他模块
import torch
import json
import numpy as np
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF
from lpips import LPIPS

from scene import Scene, GaussianModel, BilateralFilter
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams
from utils.loss_utils import ssim
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace

# 导入几何指标函数（从 Deformable-3D-Gaussians）
sys.path.insert(0, str(Path("/media/zyb/resource/SRTP/Deformable-3D-Gaussians")))
from utils.geometry_metrics import extract_gaussian_statistics, compute_chamfer_to_gt


def evaluate_spiking_gs(model_path, source_path, iteration, lpips_fn):
    """评估 Spiking GS 模型"""
    print(f"评估模型: {model_path}")
    
    # 创建参数对象（Spiking GS 需要 ArgumentParser）
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    
    # 创建 args Namespace
    args = Namespace(
        model_path=str(model_path),
        source_path=str(source_path),
        images="images",
        resolution=-1,
        white_background=False,
        data_device="cuda",
        eval=True,
        sh_degree=3,
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        exp_name="evaluation",
        depth_ratio=0.0,
        no_spike=False,
        no_cut=False,
        fil_width=1,  # 双边滤波器宽度
    )
    
    # 提取参数
    model_args = model_params.extract(args)
    pipeline_args = pipeline_params.extract(args)
    
    # 创建 GaussianModel 实例（Spiking GS 需要先创建实例）
    gaussians = GaussianModel(sh_degree=model_args.sh_degree)
    # 初始化双边滤波器（Spiking GS 需要，使用默认值）
    gaussians.bi_filter = BilateralFilter(d=1, sigmaColor=50, sigmaSpace=50)
    gaussians.bi_filter.to(device="cuda")
    
    # 加载场景
    scene = Scene(model_args, gaussians, load_iteration=iteration, shuffle=False)
    
    # 渲染测试集
    renders = []
    gts = []
    
    test_cameras = scene.getTestCameras()
    # 从训练配置读取 white_background（如果可用）
    # 否则使用 model_args 中的 white_background
    white_bg = getattr(model_args, 'white_background', False)
    bg_color = torch.tensor([1, 1, 1] if white_bg else [0, 0, 0], dtype=torch.float32, device="cuda")
    
    for idx, view in enumerate(tqdm(test_cameras, desc="渲染测试图像")):
        # 渲染图像，与训练时保持一致
        rendering = render(view, scene.gaussians, pipeline_args, bg_color)["render"]
        # 使用 clamp 确保值在 [0, 1] 范围内，与训练时保持一致
        rendering = torch.clamp(rendering, 0.0, 1.0)
        
        # GT 图像处理：与训练时保持一致
        # 训练时使用: torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
        gt_image = view.original_image.to("cuda")
        # 如果 original_image 是 4 通道（RGBA），只取前 3 通道（RGB）
        if gt_image.shape[0] > 3:
            gt_image = gt_image[0:3, :, :]
        gt_image = torch.clamp(gt_image, 0.0, 1.0)
        
        renders.append(rendering.unsqueeze(0).cuda())
        gts.append(gt_image.unsqueeze(0).cuda())
    
    # 计算指标
    psnrs = [psnr(render_img, gt_img) for render_img, gt_img in zip(renders, gts)]
    ssims = [ssim(render_img, gt_img) for render_img, gt_img in zip(renders, gts)]
    lpipss = [lpips_fn(render_img, gt_img).detach() for render_img, gt_img in zip(renders, gts)]
    l1_losses = [torch.nn.functional.l1_loss(render_img, gt_img) for render_img, gt_img in zip(renders, gts)]
    
    image_metrics = {
        "psnr": torch.tensor(psnrs).mean().item(),
        "ssim": torch.tensor(ssims).mean().item(),
        "lpips": torch.tensor(lpipss).mean().item(),
        "l1": torch.tensor(l1_losses).mean().item(),
    }
    
    # 提取结构指标
    gaussian_stats = extract_gaussian_statistics(Path(model_path), iteration)
    
    # 尝试计算 Chamfer distance，如果失败则跳过（避免内存问题）
    chamfer_dist = None
    try:
        chamfer_dist = compute_chamfer_to_gt(Path(model_path), iteration=iteration)
    except Exception as e:
        print(f"警告: 计算 Chamfer distance 失败: {e}")
        # 继续执行，不中断评估
    
    metrics = {
        **image_metrics,
        "num_gaussians": gaussian_stats.get("num_gaussians", 0),
        "ply_size_mb": gaussian_stats.get("ply_size_mb", 0.0),
    }
    
    if chamfer_dist is not None:
        metrics["chamfer_distance"] = chamfer_dist * 100
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--source_path", type=str, required=True)
    parser.add_argument("--iteration", type=int, default=20000)
    parser.add_argument("--output", type=str, required=True)
    
    args = parser.parse_args()
    
    # 初始化 LPIPS
    lpips_fn = LPIPS(net="vgg").cuda()
    
    try:
        # 评估
        metrics = evaluate_spiking_gs(
            Path(args.model_path),
            Path(args.source_path),
            args.iteration,
            lpips_fn
        )
        
        # 保存结果
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"评估完成，结果保存到: {args.output}")
    except Exception as e:
        import traceback
        error_msg = f"评估失败: {e}\n{traceback.format_exc()}"
        print(error_msg, file=sys.stderr)
        # 保存错误信息到输出文件，以便主脚本可以检测到
        with open(args.output, 'w') as f:
            json.dump({"error": str(e)}, f, indent=2)
        sys.exit(1)
