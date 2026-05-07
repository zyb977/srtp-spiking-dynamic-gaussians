#!/usr/bin/env python3
"""
评估脚本：加载已训练的模型并评估所有指标

用法:
    python evaluate_models.py --dataset D-NeRF --scene hook --iterations 20000
"""

import torch
import torchvision.transforms.functional as tf
from PIL import Image
import os
import sys
import json
from pathlib import Path
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np

# 导入项目模块
# 注意：Scene, DeformModel, GaussianModel, render 等在函数内部动态导入，避免模块冲突
from arguments import ModelParams, PipelineParams
from utils.general_utils import safe_state
from utils.loss_utils import ssim
from utils.image_utils import psnr
import lpips
from utils.geometry_metrics import extract_gaussian_statistics, compute_chamfer_to_gt
from utils.system_utils import searchForMaxIteration


# 项目路径配置
ORIGINAL_DIR = Path("/media/zyb/resource/SRTP/Deformable-3D-Gaussians_old")
SPIKING_GS_DIR = Path("/media/zyb/resource/SRTP/SpikingGS")
MODIFIED_DIR = Path("/media/zyb/resource/SRTP/Deformable-3D-Gaussians")


def render_test_images(model_path, source_path, iteration, project_type="deformable", 
                      is_blender=True, is_6dof=False, white_background=False, 
                      load2gpu_on_the_fly=False):
    """
    渲染测试集图像
    
    Args:
        model_path: 模型路径
        source_path: 数据集路径
        iteration: 迭代次数
        project_type: 项目类型 ("deformable" 或 "spiking_gs")
        is_blender: 是否为 Blender 数据集
        is_6dof: 是否为 6DOF
        white_background: 是否使用白色背景
        load2gpu_on_the_fly: 是否按需加载到 GPU
    
    Returns:
        renders: 渲染图像列表
        gts: Ground truth 图像列表
        image_names: 图像名称列表
    """
    from argparse import Namespace
    
    # 根据项目类型导入不同的模块
    if project_type == "spiking_gs":
        # Spiking GS 项目
        # 保存当前工作目录和 sys.path
        original_cwd = os.getcwd()
        original_path = sys.path.copy()
        
        # 切换到 Spiking GS 目录并修改 sys.path
        os.chdir(str(SPIKING_GS_DIR))
        sys.path.insert(0, str(SPIKING_GS_DIR))
        
        # 确保使用 Spiking GS 的子模块
        spiking_submodule_path = SPIKING_GS_DIR / "submodules" / "diff-gaussian-rasterization"
        if str(spiking_submodule_path) not in sys.path:
            sys.path.insert(0, str(spiking_submodule_path))
        
        # 清理所有可能冲突的模块，避免循环导入
        # 这是关键：必须彻底清理所有 diff_gaussian_rasterization 相关的模块
        modules_to_remove = []
        for mod_name in list(sys.modules.keys()):
            # 清理所有 diff_gaussian_rasterization 相关的模块（包括 _C 扩展）
            if 'diff_gaussian_rasterization' in mod_name:
                modules_to_remove.append(mod_name)
            # 清理所有 _C 相关的模块（C++ 扩展）
            elif '_C' in mod_name and ('diff' in mod_name or 'gaussian' in mod_name):
                modules_to_remove.append(mod_name)
            # 清理其他可能冲突的模块
            elif any(prefix in mod_name for prefix in ['gaussian_renderer', 'scene', 'utils.camera_utils', 'utils.graphics_utils', 'utils.general_utils']):
                try:
                    mod = sys.modules[mod_name]
                    if hasattr(mod, '__file__') and mod.__file__:
                        mod_path = mod.__file__
                        # 如果模块来自 Deformable-3D-Gaussians，删除它
                        if 'Deformable-3D-Gaussians' in mod_path and 'SpikingGS' not in mod_path:
                            modules_to_remove.append(mod_name)
                except:
                    pass
        
        # 按顺序删除模块（先删除子模块，再删除父模块）
        # 先删除所有 _C 扩展
        for mod_name in modules_to_remove:
            if '_C' in mod_name:
                try:
                    del sys.modules[mod_name]
                except:
                    pass
        
        # 再删除其他模块
        for mod_name in modules_to_remove:
            if '_C' not in mod_name:
                try:
                    del sys.modules[mod_name]
                except:
                    pass
        
        # 强制垃圾回收，确保模块完全清理
        import gc
        gc.collect()
        
        # 等待一小段时间，确保模块完全清理
        import time
        time.sleep(0.1)
        
        # 使用 importlib 动态导入，避免循环导入问题
        import importlib
        import importlib.util
        
        # 先导入 scene 和 arguments（它们不依赖 diff_gaussian_rasterization）
        scene_module = importlib.import_module('scene')
        SpikingScene = scene_module.Scene
        SpikingGaussianModel = scene_module.GaussianModel
        
        arguments_module = importlib.import_module('arguments')
        SpikingModelParams = arguments_module.ModelParams
        SpikingPipelineParams = arguments_module.PipelineParams
        
        # 最后导入 gaussian_renderer（它依赖 diff_gaussian_rasterization）
        # 使用 importlib 强制重新加载
        if 'gaussian_renderer' in sys.modules:
            del sys.modules['gaussian_renderer']
        
        gaussian_renderer_module = importlib.import_module('gaussian_renderer')
        spiking_render = gaussian_renderer_module.render
        
        # 恢复工作目录和 sys.path（在函数结束时）
        def restore_path():
            os.chdir(original_cwd)
            sys.path[:] = original_path
        
        # 创建参数对象
        parser = ArgumentParser()
        model_params = SpikingModelParams(parser, sentinel=True)
        
        # 创建 args Namespace
        args = Namespace(
            model_path=str(model_path),
            source_path=str(source_path),
            images="images",
            eval=True,
            white_background=white_background,
            is_blender=is_blender,
            is_6dof=is_6dof,
            load2gpu_on_the_fly=load2gpu_on_the_fly,
            sh_degree=3,
            resolution=-1,
            data_device="cuda"
        )
        
        # 提取模型参数
        model_args = model_params.extract(args)
        
        # 加载模型
        gaussians = SpikingGaussianModel(model_args.sh_degree)
        
        # 确定迭代次数
        if iteration == -1:
            iteration = searchForMaxIteration(os.path.join(model_path, "point_cloud"))
        
        scene = SpikingScene(model_args, gaussians, load_iteration=iteration, shuffle=False)
        
        bg_color = [1, 1, 1] if model_args.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        
        # 创建 PipelineParams
        pipeline_parser = ArgumentParser()
        pipeline_params = SpikingPipelineParams(pipeline_parser)
        pipeline_args = Namespace(
            convert_SHs_python=False,
            compute_cov3D_python=False,
            debug=False
        )
        pipe = pipeline_params.extract(pipeline_args)
        
        # 渲染测试集
        test_cameras = scene.getTestCameras()
        renders = []
        gts = []
        image_names = []
        
        print(f"渲染 {len(test_cameras)} 张测试图像...")
        
        with torch.no_grad():
            for idx, view in enumerate(tqdm(test_cameras, desc="渲染进度")):
                if model_args.load2gpu_on_the_fly:
                    view.load2device()
                
                # Spiking GS 不需要变形模型
                results = spiking_render(view, gaussians, pipe, background)
                rendering = results["render"]
                gt_image = view.original_image[0:3, :, :]
                
                # 转换为 [0, 1] 范围
                rendering = torch.clamp(rendering, 0.0, 1.0)
                gt_image = torch.clamp(gt_image, 0.0, 1.0)
                
                renders.append(rendering.unsqueeze(0).cuda())
                gts.append(gt_image.unsqueeze(0).cuda())
                image_names.append(f"{idx:05d}.png")
                
                if model_args.load2gpu_on_the_fly:
                    view.load2device('cpu')
        
        # 恢复工作目录和 sys.path
        restore_path()
        
    else:
        # Deformable-3D-Gaussians 项目
        # 确保使用当前项目的模块，而不是 Spiking GS 的模块
        
        # 切换到当前项目目录（Deformable-3D-Gaussians）
        current_dir = Path(__file__).parent
        original_cwd_deformable = os.getcwd()
        os.chdir(str(current_dir))
        
        # 清理 sys.path 中的 Spiking GS 路径
        sys.path = [p for p in sys.path if 'SpikingGS' not in p]
        
        # 确保使用当前项目的子模块
        submodule_path = current_dir / "submodules" / "depth-diff-gaussian-rasterization"
        if str(submodule_path) not in sys.path:
            sys.path.insert(0, str(submodule_path))
        
        # 清理可能冲突的模块（包括 scene, gaussian_renderer, utils 等）
        modules_to_remove = []
        for mod_name in list(sys.modules.keys()):
            if any(prefix in mod_name for prefix in ['scene', 'gaussian_renderer', 'diff_gaussian_rasterization', 'utils.camera_utils', 'utils.general_utils', 'utils.graphics_utils']):
                try:
                    mod = sys.modules[mod_name]
                    if hasattr(mod, '__file__') and mod.__file__:
                        mod_path = mod.__file__
                        # 如果模块来自 Spiking GS，删除它
                        if 'SpikingGS' in mod_path:
                            modules_to_remove.append(mod_name)
                except:
                    pass
        
        for mod_name in modules_to_remove:
            del sys.modules[mod_name]
        
        # 导入当前项目的模块
        from scene import Scene, DeformModel
        from scene.gaussian_model import GaussianModel
        from gaussian_renderer import render as deformable_render
        
        # 创建参数对象
        parser = ArgumentParser()
        model_params = ModelParams(parser, sentinel=True)
        
        # 创建 args Namespace
        args = Namespace(
            model_path=str(model_path),
            source_path=str(source_path),
            images="images",
            eval=True,
            white_background=white_background,
            is_blender=is_blender,
            is_6dof=is_6dof,
            load2gpu_on_the_fly=load2gpu_on_the_fly,
            sh_degree=3,
            resolution=-1,
            data_device="cuda"
        )
        
        # 提取模型参数
        model_args = model_params.extract(args)
        
        # 加载模型
        gaussians = GaussianModel(model_args.sh_degree)
        
        # 确定迭代次数
        if iteration == -1:
            iteration = searchForMaxIteration(os.path.join(model_path, "point_cloud"))
        
        scene = Scene(model_args, gaussians, load_iteration=iteration, shuffle=False)
        deform = DeformModel(model_args.is_blender, model_args.is_6dof)
        deform.load_weights(model_args.model_path, iteration=iteration)
        
        bg_color = [1, 1, 1] if model_args.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        
        # 创建 PipelineParams
        pipeline_parser = ArgumentParser()
        pipeline_params = PipelineParams(pipeline_parser)
        pipeline_args = Namespace(
            convert_SHs_python=False,
            compute_cov3D_python=False,
            debug=False
        )
        pipe = pipeline_params.extract(pipeline_args)
        
        # 渲染测试集
        test_cameras = scene.getTestCameras()
        renders = []
        gts = []
        image_names = []
        
        print(f"渲染 {len(test_cameras)} 张测试图像...")
        
        with torch.no_grad():
            for idx, view in enumerate(tqdm(test_cameras, desc="渲染进度")):
                if model_args.load2gpu_on_the_fly:
                    view.load2device()
                
                # Deformable-3D-Gaussians 需要变形模型
                fid = view.fid
                xyz = gaussians.get_xyz
                time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
                results = deformable_render(view, gaussians, pipe, background, d_xyz, d_rotation, d_scaling, model_args.is_6dof)
                
                rendering = results["render"]
                gt_image = view.original_image[0:3, :, :]
                
                # 转换为 [0, 1] 范围
                rendering = torch.clamp(rendering, 0.0, 1.0)
                gt_image = torch.clamp(gt_image, 0.0, 1.0)
                
                renders.append(rendering.unsqueeze(0).cuda())
                gts.append(gt_image.unsqueeze(0).cuda())
                image_names.append(f"{idx:05d}.png")
                
                if model_args.load2gpu_on_the_fly:
                    view.load2device('cpu')
        
        # 恢复工作目录
        os.chdir(original_cwd_deformable)
    
    return renders, gts, image_names


def compute_metrics(renders, gts, lpips_fn):
    """
    计算图像质量指标
    
    Args:
        renders: 渲染图像列表
        gts: Ground truth 图像列表
        lpips_fn: LPIPS 函数
    
    Returns:
        dict: 包含 PSNR, SSIM, LPIPS, L1 的字典
    """
    ssims = []
    psnrs = []
    lpipss = []
    l1_losses = []
    
    for render_img, gt_img in zip(renders, gts):
        ssims.append(ssim(render_img, gt_img))
        psnrs.append(psnr(render_img, gt_img))
        lpipss.append(lpips_fn(render_img, gt_img).detach())
        l1_losses.append(torch.nn.functional.l1_loss(render_img, gt_img))
    
    return {
        "psnr": torch.tensor(psnrs).mean().item(),
        "ssim": torch.tensor(ssims).mean().item(),
        "lpips": torch.tensor(lpipss).mean().item(),
        "l1": torch.tensor(l1_losses).mean().item(),
    }


def evaluate_model(model_path, source_path, iteration, project_type="deformable",
                  is_blender=True, is_6dof=False, white_background=False,
                  load2gpu_on_the_fly=False, lpips_fn=None):
    """
    评估单个模型
    
    Args:
        model_path: 模型路径
        source_path: 数据集路径
        iteration: 迭代次数
        project_type: 项目类型
        is_blender: 是否为 Blender 数据集
        is_6dof: 是否为 6DOF
        white_background: 是否使用白色背景
        load2gpu_on_the_fly: 是否按需加载到 GPU
        lpips_fn: LPIPS 函数
    
    Returns:
        dict: 评估结果
    """
    print(f"\n{'='*60}")
    print(f"评估模型: {model_path}")
    print(f"{'='*60}")
    
    try:
        # 渲染测试集
        renders, gts, image_names = render_test_images(
            model_path, source_path, iteration, project_type,
            is_blender, is_6dof, white_background, load2gpu_on_the_fly
        )
        
        # 计算图像质量指标
        image_metrics = compute_metrics(renders, gts, lpips_fn)
        
        # 提取结构指标
        gaussian_stats = extract_gaussian_statistics(Path(model_path), iteration)
        chamfer_dist = compute_chamfer_to_gt(Path(model_path), iteration=iteration)
        
        metrics = {
            **image_metrics,
            "num_gaussians": gaussian_stats.get("num_gaussians", 0),
            "ply_size_mb": gaussian_stats.get("ply_size_mb", 0.0),
        }
        
        if chamfer_dist is not None:
            metrics["chamfer_distance"] = chamfer_dist * 100  # 转换为 ×10^-2 格式
        
        # 清理 GPU 内存
        del renders, gts
        torch.cuda.empty_cache()
        
        return metrics
        
    except Exception as e:
        print(f"❌ 评估失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def compare_all_models(dataset, scene, iteration=20000):
    """
    评估并对比所有三个模型
    
    Args:
        dataset: 数据集名称 ("D-NeRF" 或 "DTU")
        scene: 场景名称 (如 "hook" 或 "scan105")
        iteration: 迭代次数
    """
    print(f"\n{'='*60}")
    print(f"评估所有模型")
    print(f"数据集: {dataset}/{scene}")
    print(f"迭代次数: {iteration}")
    print(f"{'='*60}\n")
    
    # 初始化 LPIPS
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    lpips_fn = lpips.LPIPS(net='vgg').to(device)
    
    # 数据集路径和参数配置
    if dataset == "D-NeRF":
        source_path = f"data/D-NeRF/{scene}"
        is_blender = True
        is_6dof = False
        white_background = False
    elif dataset == "DTU":
        source_path = f"data/DTU/{scene}"  # Deformable-3D-Gaussians 的 DTU 路径
        is_blender = False  # DTU 不是 Blender 格式
        is_6dof = False
        white_background = False
    else:
        print(f"⚠️  未知数据集: {dataset}")
        return
    
    # 评估原始版本（包含数据集名称，避免不同数据集的结果互相覆盖）
    # 先尝试新格式（包含数据集名称）
    original_model_path = ORIGINAL_DIR / "output" / f"{dataset}_{scene}_original"
    if not original_model_path.exists():
        # 如果新格式不存在，尝试旧格式（兼容性，用于 D-NeRF 的旧结果）
        original_model_path = ORIGINAL_DIR / "output" / f"{scene}_original"
    original_source_path = ORIGINAL_DIR / source_path
    
    print(f"\n1. 评估原始版本...")
    original_metrics = evaluate_model(
        original_model_path,
        original_source_path,
        iteration,
        project_type="deformable",
        is_blender=is_blender,
        is_6dof=is_6dof,
        white_background=white_background,
        load2gpu_on_the_fly=False,
        lpips_fn=lpips_fn
    )
    
    # 评估 Spiking GS（使用独立的子进程，避免模块冲突）
    # 先尝试新格式（包含数据集名称）
    spiking_gs_model_path = SPIKING_GS_DIR / "output" / f"{dataset}_{scene}_spiking_gs"
    if not spiking_gs_model_path.exists():
        # 如果新格式不存在，尝试旧格式（兼容性，用于 D-NeRF 的旧结果）
        spiking_gs_model_path = SPIKING_GS_DIR / "output" / f"{scene}_spiking_gs"
    
    # Spiking GS 的数据集路径
    if dataset == "D-NeRF":
        spiking_gs_source_path = SPIKING_GS_DIR / "data" / "dex_nerf" / scene
    elif dataset == "DTU":
        spiking_gs_source_path = SPIKING_GS_DIR / "data" / "2ddtu" / scene
    else:
        spiking_gs_source_path = SPIKING_GS_DIR / "data" / dataset / scene
    
    print(f"\n2. 评估 Spiking GS...")
    # 使用子进程运行独立的评估脚本
    import subprocess
    import tempfile
    
    temp_output = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
    temp_output.close()
    
    standalone_script = MODIFIED_DIR / "evaluate_spiking_gs_standalone.py"
    if standalone_script.exists():
        try:
            # 设置环境变量，确保 CUDA 库路径正确
            env = os.environ.copy()
            cuda_lib_path = "/usr/local/cuda-11.8/lib64"
            if cuda_lib_path not in env.get("LD_LIBRARY_PATH", ""):
                env["LD_LIBRARY_PATH"] = cuda_lib_path + ":" + env.get("LD_LIBRARY_PATH", "")
            
            result = subprocess.run(
                [
                    sys.executable,
                    str(standalone_script),
                    "--model_path", str(spiking_gs_model_path),
                    "--source_path", str(spiking_gs_source_path),
                    "--iteration", str(iteration),
                    "--output", temp_output.name
                ],
                cwd=str(SPIKING_GS_DIR),
                env=env,  # 传递修改后的环境变量
                capture_output=True,
                text=True,
                timeout=600  # 10分钟超时
            )
            
            if result.returncode == 0:
                # 检查文件是否存在且不为空
                if os.path.exists(temp_output.name) and os.path.getsize(temp_output.name) > 0:
                    try:
                        with open(temp_output.name, 'r') as f:
                            content = f.read().strip()
                            if content:
                                spiking_gs_metrics = json.loads(content)
                                print("✅ Spiking GS 评估成功")
                            else:
                                print(f"⚠️  Spiking GS 评估输出文件为空")
                                print(f"stdout: {result.stdout[-500:] if result.stdout else 'None'}")
                                print(f"stderr: {result.stderr[-500:] if result.stderr else 'None'}")
                                spiking_gs_metrics = None
                    except json.JSONDecodeError as e:
                        print(f"❌ Spiking GS 评估结果JSON解析失败: {e}")
                        print(f"文件内容前500字符: {content[:500] if 'content' in locals() else '无法读取'}")
                        print(f"stdout: {result.stdout[-500:] if result.stdout else 'None'}")
                        print(f"stderr: {result.stderr[-500:] if result.stderr else 'None'}")
                        spiking_gs_metrics = None
                else:
                    print(f"⚠️  Spiking GS 评估输出文件不存在或为空")
                    print(f"stdout: {result.stdout[-500:] if result.stdout else 'None'}")
                    print(f"stderr: {result.stderr[-500:] if result.stderr else 'None'}")
                    spiking_gs_metrics = None
            else:
                print(f"❌ Spiking GS 评估失败 (返回码: {result.returncode})")
                print(f"stdout: {result.stdout[-1000:] if result.stdout else 'None'}")
                print(f"stderr: {result.stderr[-1000:] if result.stderr else 'None'}")
                spiking_gs_metrics = None
        except subprocess.TimeoutExpired:
            print("❌ Spiking GS 评估超时")
            spiking_gs_metrics = None
        except Exception as e:
            print(f"❌ Spiking GS 评估失败: {e}")
            spiking_gs_metrics = None
        finally:
            # 清理临时文件
            try:
                os.unlink(temp_output.name)
            except:
                pass
    else:
        # 如果独立脚本不存在，尝试直接评估（可能失败）
        print("⚠️  独立评估脚本不存在，尝试直接评估（可能失败）...")
        spiking_gs_metrics = evaluate_model(
            spiking_gs_model_path,
            spiking_gs_source_path,
            iteration,
            project_type="spiking_gs",
            is_blender=is_blender,
            is_6dof=is_6dof,
            white_background=white_background,
            load2gpu_on_the_fly=False,
            lpips_fn=lpips_fn
        )
    
    # 评估结合版本（包含数据集名称，避免不同数据集的结果互相覆盖）
    # 先尝试新格式（包含数据集名称）
    modified_model_path = MODIFIED_DIR / "output" / f"{dataset}_{scene}_modified"
    if not modified_model_path.exists():
        # 如果新格式不存在，尝试旧格式（兼容性，用于 D-NeRF 的旧结果）
        modified_model_path = MODIFIED_DIR / "output" / f"{scene}_modified"
    modified_source_path = MODIFIED_DIR / source_path
    
    print(f"\n3. 评估结合版本...")
    modified_metrics = evaluate_model(
        modified_model_path,
        modified_source_path,
        iteration,
        project_type="deformable",
        is_blender=is_blender,
        is_6dof=is_6dof,
        white_background=white_background,
        load2gpu_on_the_fly=False,
        lpips_fn=lpips_fn
    )
    
    # 打印对比结果
    print(f"\n{'='*60}")
    print("对比结果")
    print(f"{'='*60}\n")
    
    # 图像质量指标
    print("【图像质量指标对比】")
    print(f"{'指标':<20} {'原始Deformable':<20} {'Spiking GS':<20} {'结合版本':<20}")
    print("-" * 80)
    
    # 显示所有可用的指标（即使某些模型失败）
    has_any_metrics = False
    if original_metrics or spiking_gs_metrics or modified_metrics:
        orig_psnr = original_metrics.get('psnr', 0) if original_metrics else 0
        spiking_psnr = spiking_gs_metrics.get('psnr', 0) if spiking_gs_metrics else 0
        mod_psnr = modified_metrics.get('psnr', 0) if modified_metrics else 0
        if orig_psnr > 0 or spiking_psnr > 0 or mod_psnr > 0:
            print(f"{'PSNR (dB)':<20} {orig_psnr:<20.4f} {spiking_psnr:<20.4f} {mod_psnr:<20.4f}")
            has_any_metrics = True
        
        orig_ssim = original_metrics.get('ssim', 0) if original_metrics else 0
        spiking_ssim = spiking_gs_metrics.get('ssim', 0) if spiking_gs_metrics else 0
        mod_ssim = modified_metrics.get('ssim', 0) if modified_metrics else 0
        if orig_ssim > 0 or spiking_ssim > 0 or mod_ssim > 0:
            print(f"{'SSIM':<20} {orig_ssim:<20.4f} {spiking_ssim:<20.4f} {mod_ssim:<20.4f}")
            has_any_metrics = True
        
        orig_lpips = original_metrics.get('lpips', 0) if original_metrics else 0
        spiking_lpips = spiking_gs_metrics.get('lpips', 0) if spiking_gs_metrics else 0
        mod_lpips = modified_metrics.get('lpips', 0) if modified_metrics else 0
        if orig_lpips > 0 or spiking_lpips > 0 or mod_lpips > 0:
            print(f"{'LPIPS':<20} {orig_lpips:<20.4f} {spiking_lpips:<20.4f} {mod_lpips:<20.4f}")
            has_any_metrics = True
        
        orig_l1 = original_metrics.get('l1', 0) if original_metrics else 0
        spiking_l1 = spiking_gs_metrics.get('l1', 0) if spiking_gs_metrics else 0
        mod_l1 = modified_metrics.get('l1', 0) if modified_metrics else 0
        if orig_l1 > 0 or spiking_l1 > 0 or mod_l1 > 0:
            print(f"{'L1 Loss':<20} {orig_l1:<20.6f} {spiking_l1:<20.6f} {mod_l1:<20.6f}")
            has_any_metrics = True
    
    if not has_any_metrics:
        print("⚠️  未找到图像质量指标")
    
    # 结构指标
    print("\n【结构指标对比】")
    print(f"{'指标':<30} {'原始Deformable':<25} {'Spiking GS':<25} {'结合版本':<25}")
    print("-" * 105)
    
    # 显示所有可用的结构指标（即使某些模型失败）
    if original_metrics or spiking_gs_metrics or modified_metrics:
        orig_num = original_metrics.get("num_gaussians", 0) if original_metrics else 0
        spiking_num = spiking_gs_metrics.get("num_gaussians", 0) if spiking_gs_metrics else 0
        mod_num = modified_metrics.get("num_gaussians", 0) if modified_metrics else 0
        if orig_num > 0 or spiking_num > 0 or mod_num > 0:
            print(f"{'高斯点数量 (#G, k)':<30} {orig_num/1000 if orig_num > 0 else 'N/A':<25} {spiking_num/1000 if spiking_num > 0 else 'N/A':<25} {mod_num/1000 if mod_num > 0 else 'N/A':<25}")
        
        orig_size = original_metrics.get("ply_size_mb", 0) if original_metrics else 0
        spiking_size = spiking_gs_metrics.get("ply_size_mb", 0) if spiking_gs_metrics else 0
        mod_size = modified_metrics.get("ply_size_mb", 0) if modified_metrics else 0
        if orig_size > 0 or spiking_size > 0 or mod_size > 0:
            print(f"{'模型大小 (MB)':<30} {orig_size if orig_size > 0 else 'N/A':<25} {spiking_size if spiking_size > 0 else 'N/A':<25} {mod_size if mod_size > 0 else 'N/A':<25}")
        
        orig_chamfer = original_metrics.get("chamfer_distance", 0) if original_metrics else 0
        spiking_chamfer = spiking_gs_metrics.get("chamfer_distance", 0) if spiking_gs_metrics else 0
        mod_chamfer = modified_metrics.get("chamfer_distance", 0) if modified_metrics else 0
        if orig_chamfer > 0 or spiking_chamfer > 0 or mod_chamfer > 0:
            print(f"{'Chamfer Distance (×10⁻²)':<30} {orig_chamfer if orig_chamfer > 0 else 'N/A':<25} {spiking_chamfer if spiking_chamfer > 0 else 'N/A':<25} {mod_chamfer if mod_chamfer > 0 else 'N/A':<25}")
    
    # 保存结果
    results = {
        "original_deformable": original_metrics or {},
        "spiking_gs": spiking_gs_metrics or {},
        "modified_combined": modified_metrics or {},
    }
    
    output_file = MODIFIED_DIR / f"evaluation_{scene}_{iteration}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n评估结果已保存到: {output_file}")
    
    # 计算改进百分比
    if original_metrics and modified_metrics:
        print(f"\n【总结（相对于原始 Deformable-3D-Gaussians）】")
        if "psnr" in original_metrics and "psnr" in modified_metrics and original_metrics["psnr"] > 0:
            psnr_change = ((modified_metrics["psnr"] - original_metrics["psnr"]) / original_metrics["psnr"]) * 100
            print(f"结合版本 PSNR 变化: {psnr_change:+.2f}%")
        
        if "ssim" in original_metrics and "ssim" in modified_metrics and original_metrics["ssim"] > 0:
            ssim_change = ((modified_metrics["ssim"] - original_metrics["ssim"]) / original_metrics["ssim"]) * 100
            print(f"结合版本 SSIM 变化: {ssim_change:+.2f}%")
        
        if "lpips" in original_metrics and "lpips" in modified_metrics and original_metrics["lpips"] > 0:
            lpips_change = ((modified_metrics["lpips"] - original_metrics["lpips"]) / original_metrics["lpips"]) * 100
            print(f"结合版本 LPIPS 变化: {lpips_change:+.2f}%")
        
        if "num_gaussians" in original_metrics and "num_gaussians" in modified_metrics and original_metrics["num_gaussians"] > 0:
            num_reduction = ((original_metrics["num_gaussians"] - modified_metrics["num_gaussians"]) / original_metrics["num_gaussians"]) * 100
            print(f"结合版本高斯点数量减少: {num_reduction:+.2f}%")
        
        if "ply_size_mb" in original_metrics and "ply_size_mb" in modified_metrics and original_metrics["ply_size_mb"] > 0:
            size_reduction = ((original_metrics["ply_size_mb"] - modified_metrics["ply_size_mb"]) / original_metrics["ply_size_mb"]) * 100
            print(f"结合版本模型大小减少: {size_reduction:+.2f}%")
    
    if spiking_gs_metrics and original_metrics:
        print(f"\n【Spiking GS（相对于原始 Deformable-3D-Gaussians）】")
        if "psnr" in spiking_gs_metrics and "psnr" in original_metrics and original_metrics["psnr"] > 0:
            spiking_psnr_change = ((spiking_gs_metrics["psnr"] - original_metrics["psnr"]) / original_metrics["psnr"]) * 100
            print(f"Spiking GS PSNR 变化: {spiking_psnr_change:+.2f}%")
        
        if "num_gaussians" in spiking_gs_metrics and "num_gaussians" in original_metrics and original_metrics["num_gaussians"] > 0:
            spiking_num_change = ((spiking_gs_metrics["num_gaussians"] - original_metrics["num_gaussians"]) / original_metrics["num_gaussians"]) * 100
            print(f"Spiking GS 高斯点数量变化: {spiking_num_change:+.2f}%")


if __name__ == "__main__":
    parser = ArgumentParser(description="评估已训练的模型")
    parser.add_argument("--dataset", type=str, default="D-NeRF", 
                       choices=["D-NeRF", "DTU"],
                       help="数据集名称: D-NeRF (动态场景) 或 DTU (静态场景，有GT mesh)")
    parser.add_argument("--scene", type=str, required=True, help="场景名称")
    parser.add_argument("--iterations", type=int, default=20000, help="迭代次数")
    parser.add_argument("--quick-test", action="store_true",
                       help="快速测试模式：设置迭代次数为1000，用于debug和快速验证环境")
    parser.add_argument("--quiet", action="store_true", help="静默模式")
    
    args = parser.parse_args()
    
    # 快速测试模式：自动设置迭代次数为1000
    if args.quick_test:
        if args.iterations == 20000:  # 如果用户没有手动指定迭代次数
            args.iterations = 1000
            print(f"\n{'='*60}")
            print("⚠️  快速测试模式已启用")
            print(f"   迭代次数已自动设置为: {args.iterations}")
            print(f"   用于快速验证环境和调试")
            print(f"{'='*60}\n")
    
    # 初始化系统状态
    safe_state(args.quiet)
    
    # 切换到项目目录
    os.chdir(MODIFIED_DIR)
    
    # 评估所有模型
    compare_all_models(args.dataset, args.scene, args.iterations)

