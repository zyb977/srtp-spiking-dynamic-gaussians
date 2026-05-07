#!/usr/bin/env python3
"""
对比实验脚本：比较原始 Deformable-3D-Gaussians 和带不透明度剪枝的版本

使用方法:
    python compare_experiments.py --dataset D-NeRF --scene hook --iterations 20000
"""

import os
import sys
import subprocess
import json
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from utils.geometry_metrics import (
    extract_gaussian_statistics,
    compute_chamfer_to_gt,
    count_gaussians_from_ply
)

# 项目路径配置
BASE_DIR = Path(__file__).parent.absolute()
ORIGINAL_DIR = BASE_DIR.parent / "Deformable-3D-Gaussians_old"
MODIFIED_DIR = BASE_DIR
SPIKING_GS_DIR = BASE_DIR.parent / "SpikingGS"

def run_training(project_dir, dataset, scene, iterations, output_suffix, project_type="deformable"):
    """
    运行训练并返回结果
    
    Args:
        project_dir: 项目目录路径
        dataset: 数据集名称 ("D-NeRF" 或 "DTU")
        scene: 场景名称
        iterations: 迭代次数
        output_suffix: 输出后缀
        project_type: 项目类型，"deformable" 或 "spiking_gs"
    """
    print(f"\n{'='*60}")
    print(f"训练: {project_dir.name} ({output_suffix})")
    print(f"数据集: {dataset}/{scene}")
    print(f"迭代次数: {iterations}")
    print(f"项目类型: {project_type}")
    print(f"{'='*60}\n")
    
    # 确定数据集路径（根据数据集类型和项目类型）
    if dataset == "D-NeRF":
        # D-NeRF 数据集路径
        if project_type == "spiking_gs":
            source_path = f"data/dex_nerf/{scene}"
        else:
            source_path = f"data/D-NeRF/{scene}"
    elif dataset == "DTU":
        # DTU 数据集路径
        if project_type == "spiking_gs":
            # Spiking GS 使用 data/2ddtu/{scene} 格式
            source_path = f"data/2ddtu/{scene}"
        else:
            # Deformable-3D-Gaussians 使用 data/DTU/{scene} 格式
            source_path = f"data/DTU/{scene}"
    else:
        # 其他数据集
        if project_type == "spiking_gs":
            if dataset == "nerf_synthetic":
                source_path = f"data/nerf_synthetic/{scene}"
            elif dataset == "dex_nerf":
                source_path = f"data/dex_nerf/{scene}"
            else:
                source_path = f"data/{dataset}/{scene}"
        else:
            source_path = f"data/{dataset}/{scene}"
    
    # 输出路径：包含数据集名称，避免不同数据集的结果互相覆盖
    output_path = f"output/{dataset}_{scene}_{output_suffix}"
    
    # 构建训练命令（控制变量：使用相同的迭代次数）
    if project_type == "spiking_gs":
        # Spiking GS 的训练命令格式
        # 使用 conda run 确保在正确的环境中运行
        conda_exe = shutil.which("conda") or os.environ.get("CONDA_EXE", "conda")
        
        # 检查 conda 是否可用
        try:
            result = subprocess.run([conda_exe, "--version"], capture_output=True, timeout=2)
            conda_available = result.returncode == 0
        except:
            conda_available = False
        
        if conda_available:
            # 使用 conda run 在指定环境中运行
            cmd = [
                conda_exe, "run", "-n", "spiking-gs-py310", "--no-capture-output",
                "python", "train.py",
                "-s", source_path,
                "-m", output_path,
                "--eval",
                "--iterations", str(iterations),
                "--test_iterations", str(iterations),  # Spiking GS 需要单独指定测试迭代
                "--save_iterations", str(iterations)
            ]
            print("注意: 使用 conda run 在 spiking-gs-py310 环境中运行 Spiking GS\n")
        else:
            # 如果 conda 不可用，直接使用 python（假设已在正确环境中）
            cmd = [
                "python", "train.py",
                "-s", source_path,
                "-m", output_path,
                "--eval",
                "--iterations", str(iterations),
                "--test_iterations", str(iterations),  # Spiking GS 需要单独指定测试迭代
                "--save_iterations", str(iterations)
            ]
            print("⚠️  警告: 无法使用 conda run，假设已在 spiking-gs-py310 环境中\n")
    else:
        # Deformable-3D-Gaussians 的训练命令格式
        # 只在最后评估一次，避免中间评估时的内存问题
        cmd = [
            "python", "train.py",
            "-s", source_path,
            "-m", output_path,
            "--eval",
            "--iterations", str(iterations),
            "--test_iterations", str(iterations)  # 只在最后评估一次
        ]
        
        # 根据数据集类型添加不同的参数
        if dataset == "D-NeRF":
            # D-NeRF 是 Blender 格式的动态场景
            cmd.extend(["--is_blender"])
        elif dataset == "DTU":
            # DTU 是静态场景，不需要 is_blender
            # DTU 数据集会自动通过 cameras_sphere.npz 识别
            pass
    
    # 切换到项目目录
    original_cwd = os.getcwd()
    os.chdir(project_dir)
    
    # 为每个版本设置正确的 PYTHONPATH，确保使用各自的子模块
    env = os.environ.copy()
    pythonpath_parts = []
    
    if project_type == "spiking_gs":
        # Spiking GS：清空 PYTHONPATH，确保使用已安装的版本（site-packages 中的）
        # 移除所有 submodules 路径，只使用 site-packages
        existing_pythonpath = env.get('PYTHONPATH', '')
        if existing_pythonpath:
            paths = existing_pythonpath.split(os.pathsep)
            # 移除包含 submodules 的路径
            paths = [p for p in paths if 'submodules' not in p]
            pythonpath_parts = paths
        else:
            pythonpath_parts = []
        env['PYTHONPATH'] = os.pathsep.join(pythonpath_parts) if pythonpath_parts else ''
        print("注意: Spiking GS 使用已安装的子模块版本（site-packages）\n")
    else:
        # 原始版本和结合版本：优先使用自己的子模块
        # 将子模块路径放在最前面，确保优先导入
        submodule_path = os.path.join(project_dir, 'submodules', 'depth-diff-gaussian-rasterization')
        if os.path.exists(submodule_path):
            # 将子模块路径放在最前面
            pythonpath_parts = [submodule_path]
            # 保留现有的 PYTHONPATH（但移除其他 submodules 路径）
            existing_pythonpath = env.get('PYTHONPATH', '')
            if existing_pythonpath:
                existing_paths = existing_pythonpath.split(os.pathsep)
                # 移除其他 submodules 路径，但保留其他路径
                existing_paths = [p for p in existing_paths if 'submodules' not in p and p != submodule_path]
                pythonpath_parts.extend(existing_paths)
            env['PYTHONPATH'] = os.pathsep.join(pythonpath_parts)
            print(f"注意: {project_type} 版本优先使用自己的子模块: {submodule_path}\n")
        else:
            # 如果子模块不存在，使用默认 PYTHONPATH
            print(f"警告: 子模块路径不存在: {submodule_path}，使用默认导入\n")
    
    try:
        # 运行训练（实时显示输出）
        print(f"执行命令: {' '.join(cmd)}")
        print(f"工作目录: {project_dir}\n")
        if project_type == "spiking_gs":
            print("注意: 已设置 PYTHONPATH 以确保使用正确安装的子模块版本\n")
        
        # 使用实时输出，同时保存到变量
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env  # 使用修改后的环境变量
        )
        
        # 实时打印输出
        stdout_lines = []
        for line in process.stdout:
            print(line, end='', flush=True)
            stdout_lines.append(line)
        
        # 等待进程完成
        returncode = process.wait()
        
        stdout = ''.join(stdout_lines)
        
        # 返回结果
        return {
            "success": returncode == 0,
            "stdout": stdout,
            "stderr": "",  # stderr 已经合并到 stdout
            "returncode": returncode,
            "output_path": output_path
        }
    finally:
        os.chdir(original_cwd)

def extract_metrics(output_dir, iteration=-1):
    """从训练输出中提取指标"""
    metrics_file = Path(output_dir) / "results.json"
    
    metrics = {}
    
    # 提取图像质量指标（PSNR, SSIM, LPIPS）
    if metrics_file.exists():
        try:
            with open(metrics_file, 'r') as f:
                data = json.load(f)
            
            # 尝试两种格式：
            # 格式1: {"test": {"ours_20000": {"psnr": ..., "ssim": ..., "lpips": ...}}}
            # 格式2: {"ours_20000": {"PSNR": ..., "SSIM": ..., "LPIPS": ...}}
            if "test" in data:
                # 格式1：有 test 键
                for key in ["ours_30000", "ours_20000", f"ours_{iteration}"]:
                    if key in data["test"]:
                        metrics.update({
                            "psnr": data["test"][key].get("psnr", data["test"][key].get("PSNR", 0)),
                            "ssim": data["test"][key].get("ssim", data["test"][key].get("SSIM", 0)),
                            "lpips": data["test"][key].get("lpips", data["test"][key].get("LPIPS", 0)),
                        })
                        break
            else:
                # 格式2：直接是 ours_* 键
                for key in ["ours_30000", "ours_20000", f"ours_{iteration}"]:
                    if key in data:
                        metrics.update({
                            "psnr": data[key].get("psnr", data[key].get("PSNR", 0)),
                            "ssim": data[key].get("ssim", data[key].get("SSIM", 0)),
                            "lpips": data[key].get("lpips", data[key].get("LPIPS", 0)),
                        })
                        break
        except Exception as e:
            print(f"警告: 无法读取指标文件 {metrics_file}: {e}")
    
    # 提取结构指标（高斯点数量、Chamfer distance）
    try:
        gaussian_stats = extract_gaussian_statistics(Path(output_dir), iteration)
        metrics["num_gaussians"] = gaussian_stats.get("num_gaussians", 0)
        metrics["ply_size_mb"] = gaussian_stats.get("ply_size_mb", 0.0)
        
        # 尝试计算 Chamfer distance（如果有 ground truth）
        chamfer_dist = compute_chamfer_to_gt(Path(output_dir), iteration=iteration)
        if chamfer_dist is not None:
            metrics["chamfer_distance"] = chamfer_dist * 100  # 转换为 ×10^-2 格式，与论文一致
    
    except Exception as e:
        print(f"警告: 提取结构指标失败: {e}")
    
    return metrics if metrics else None

def parse_training_log(stdout):
    """从训练日志中解析最终指标"""
    metrics = {}
    
    # 查找最终 PSNR
    lines = stdout.split('\n')
    for line in lines:
        if "[ITER" in line and "Evaluating test" in line:
            # 格式: [ITER 20000] Evaluating test: L1 0.004416126757860184 PSNR 34.17799758911133
            parts = line.split()
            for i, part in enumerate(parts):
                if part == "PSNR" and i + 1 < len(parts):
                    try:
                        metrics["psnr"] = float(parts[i + 1])
                    except:
                        pass
                if part == "L1" and i + 1 < len(parts):
                    try:
                        metrics["l1"] = float(parts[i + 1])
                    except:
                        pass
    
    return metrics

def extract_training_time(output_dir):
    """从 training_time.txt 文件中提取训练时间信息"""
    time_file = Path(output_dir) / "training_time.txt"
    
    if not time_file.exists():
        return None
    
    try:
        time_info = {}
        with open(time_file, 'r') as f:
            for line in f:
                line = line.strip()
                if "总训练时间:" in line:
                    # 格式: 总训练时间: 180.25 秒 (3.00 分钟)
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == "秒" and i > 0:
                            try:
                                time_info["total_time_seconds"] = float(parts[i-1])
                            except:
                                pass
                        if part == "分钟" and i > 0:
                            try:
                                time_info["total_time_minutes"] = float(parts[i-1])
                            except:
                                pass
                elif "平均每次迭代时间:" in line:
                    # 格式: 平均每次迭代时间: 9.01 ms
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == "ms" and i > 0:
                            try:
                                time_info["avg_iter_time_ms"] = float(parts[i-1])
                            except:
                                pass
                elif "平均训练速度:" in line:
                    # 格式: 平均训练速度: 110.85 it/s
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == "it/s" and i > 0:
                            try:
                                time_info["avg_speed_its_per_sec"] = float(parts[i-1])
                            except:
                                pass
                elif "总迭代次数:" in line:
                    # 格式: 总迭代次数: 20000
                    parts = line.split()
                    if len(parts) > 1:
                        try:
                            time_info["total_iterations"] = int(parts[-1])
                        except:
                            pass
        
        return time_info if time_info else None
    except Exception as e:
        print(f"警告: 无法读取时间文件 {time_file}: {e}")
        return None

def compare_results(original_result=None, modified_result=None, spiking_gs_result=None,
                    original_metrics=None, modified_metrics=None, spiking_gs_metrics=None,
                    original_time=None, modified_time=None, spiking_gs_time=None):
    """对比三个版本的结果"""
    print(f"\n{'='*60}")
    print("对比结果")
    print(f"{'='*60}\n")
    
    comparison = {
        "original_deformable": {
            "success": original_result["success"] if original_result else True,
            "metrics": original_metrics or {},
            "time": original_time or {},
        },
        "spiking_gs": {
            "success": spiking_gs_result["success"] if spiking_gs_result else True,
            "metrics": spiking_gs_metrics or {},
            "time": spiking_gs_time or {},
        },
        "modified_combined": {
            "success": modified_result["success"] if modified_result else True,
            "metrics": modified_metrics or {},
            "time": modified_time or {},
        }
    }
    
    # 打印性能指标对比表格
    print("【图像质量指标对比】")
    print(f"{'指标':<20} {'原始Deformable':<20} {'Spiking GS':<20} {'结合版本':<20}")
    print("-" * 80)
    
    # 收集所有可用的指标
    all_metrics = {}
    if original_metrics:
        all_metrics["original"] = original_metrics
    if spiking_gs_metrics:
        all_metrics["spiking_gs"] = spiking_gs_metrics
    if modified_metrics:
        all_metrics["modified"] = modified_metrics
    
    # 显示所有指标
    has_any_metrics = False
    for key in ["psnr", "ssim", "lpips", "l1"]:
        orig_val = original_metrics.get(key, 0) if original_metrics else 0
        spiking_val = spiking_gs_metrics.get(key, 0) if spiking_gs_metrics else 0
        mod_val = modified_metrics.get(key, 0) if modified_metrics else 0
        
        if orig_val != 0 or spiking_val != 0 or mod_val != 0:
            # 格式化显示
            if key == "psnr":
                print(f"{'PSNR (dB)':<20} {orig_val:<20.4f} {spiking_val:<20.4f} {mod_val:<20.4f}")
            elif key == "ssim":
                print(f"{'SSIM':<20} {orig_val:<20.4f} {spiking_val:<20.4f} {mod_val:<20.4f}")
            elif key == "lpips":
                print(f"{'LPIPS':<20} {orig_val:<20.4f} {spiking_val:<20.4f} {mod_val:<20.4f}")
            elif key == "l1":
                print(f"{'L1 Loss':<20} {orig_val:<20.6f} {spiking_val:<20.6f} {mod_val:<20.6f}")
            has_any_metrics = True
    
    if not has_any_metrics:
        print("⚠️  未找到图像质量指标（PSNR, SSIM, LPIPS）")
        print("   提示：需要运行评估脚本生成 results.json 文件")
        print("   或检查训练日志中是否包含 PSNR 信息")
    
    # 打印结构指标对比表格
    print("\n【结构指标对比】")
    print(f"{'指标':<30} {'原始Deformable':<25} {'Spiking GS':<25} {'结合版本':<25}")
    print("-" * 105)
    
    if original_metrics or spiking_gs_metrics or modified_metrics:
        # Chamfer distance
        orig_chamfer = original_metrics.get("chamfer_distance", 0) if original_metrics else 0
        spiking_chamfer = spiking_gs_metrics.get("chamfer_distance", 0) if spiking_gs_metrics else 0
        mod_chamfer = modified_metrics.get("chamfer_distance", 0) if modified_metrics else 0
        if orig_chamfer > 0 or spiking_chamfer > 0 or mod_chamfer > 0:
            print(f"{'Chamfer Distance (×10⁻²)':<30} {orig_chamfer:<25.4f} {spiking_chamfer:<25.4f} {mod_chamfer:<25.4f}")
        
        # 高斯点数量
        orig_num = original_metrics.get("num_gaussians", 0) if original_metrics else 0
        spiking_num = spiking_gs_metrics.get("num_gaussians", 0) if spiking_gs_metrics else 0
        mod_num = modified_metrics.get("num_gaussians", 0) if modified_metrics else 0
        if orig_num > 0 or spiking_num > 0 or mod_num > 0:
            # 转换为 k 单位显示
            orig_k = orig_num / 1000
            spiking_k = spiking_num / 1000
            mod_k = mod_num / 1000
            print(f"{'高斯点数量 (#G, k)':<30} {orig_k:<25.2f} {spiking_k:<25.2f} {mod_k:<25.2f}")
        
        # PLY 文件大小
        orig_size = original_metrics.get("ply_size_mb", 0) if original_metrics else 0
        spiking_size = spiking_gs_metrics.get("ply_size_mb", 0) if spiking_gs_metrics else 0
        mod_size = modified_metrics.get("ply_size_mb", 0) if modified_metrics else 0
        if orig_size > 0 or spiking_size > 0 or mod_size > 0:
            print(f"{'模型大小 (MB)':<30} {orig_size:<25.2f} {spiking_size:<25.2f} {mod_size:<25.2f}")
    
    # 打印训练时间对比表格
    print("\n【训练时间对比】")
    print(f"{'指标':<30} {'原始Deformable':<25} {'Spiking GS':<25} {'结合版本':<25}")
    print("-" * 105)
    
    if original_time or spiking_gs_time or modified_time:
        # 总训练时间
        orig_total = original_time.get("total_time_seconds", 0) if original_time else 0
        spiking_total = spiking_gs_time.get("total_time_seconds", 0) if spiking_gs_time else 0
        mod_total = modified_time.get("total_time_seconds", 0) if modified_time else 0
        if orig_total > 0 or spiking_total > 0 or mod_total > 0:
            print(f"{'总训练时间 (秒)':<30} {orig_total:<25.2f} {spiking_total:<25.2f} {mod_total:<25.2f}")
        
        # 平均迭代时间
        orig_iter = original_time.get("avg_iter_time_ms", 0) if original_time else 0
        spiking_iter = spiking_gs_time.get("avg_iter_time_ms", 0) if spiking_gs_time else 0
        mod_iter = modified_time.get("avg_iter_time_ms", 0) if modified_time else 0
        if orig_iter > 0 or spiking_iter > 0 or mod_iter > 0:
            print(f"{'平均迭代时间 (ms)':<30} {orig_iter:<25.2f} {spiking_iter:<25.2f} {mod_iter:<25.2f}")
        
        # 训练速度
        orig_speed = original_time.get("avg_speed_its_per_sec", 0) if original_time else 0
        spiking_speed = spiking_gs_time.get("avg_speed_its_per_sec", 0) if spiking_gs_time else 0
        mod_speed = modified_time.get("avg_speed_its_per_sec", 0) if modified_time else 0
        if orig_speed > 0 or spiking_speed > 0 or mod_speed > 0:
            print(f"{'训练速度 (it/s)':<30} {orig_speed:<25.2f} {spiking_speed:<25.2f} {mod_speed:<25.2f}")
    
    # 计算改进百分比（相对于原始版本）
    print(f"\n【总结（相对于原始 Deformable-3D-Gaussians）】")
    if original_metrics and modified_metrics and "psnr" in original_metrics and "psnr" in modified_metrics:
        psnr_change = ((modified_metrics["psnr"] - original_metrics["psnr"]) / original_metrics["psnr"]) * 100
        print(f"结合版本 PSNR 变化: {psnr_change:+.2f}%")
    
    if spiking_gs_metrics and original_metrics and "psnr" in spiking_gs_metrics and "psnr" in original_metrics:
        spiking_psnr_change = ((spiking_gs_metrics["psnr"] - original_metrics["psnr"]) / original_metrics["psnr"]) * 100
        print(f"Spiking GS PSNR 变化: {spiking_psnr_change:+.2f}%")
    
    if original_time and modified_time:
        orig_total = original_time.get("total_time_seconds", 0)
        mod_total = modified_time.get("total_time_seconds", 0)
        if orig_total > 0 and mod_total > 0:
            time_improvement = ((orig_total - mod_total) / orig_total) * 100
            print(f"结合版本训练时间改进: {time_improvement:+.2f}%")
    
    if original_time and spiking_gs_time:
        spiking_total = spiking_gs_time.get("total_time_seconds", 0)
        if orig_total > 0 and spiking_total > 0:
            spiking_time_change = ((spiking_total - orig_total) / orig_total) * 100
            print(f"Spiking GS 训练时间变化: {spiking_time_change:+.2f}%")
    
    return comparison

def main():
    parser = argparse.ArgumentParser(description="对比三个版本的训练结果：原始 Deformable-3D-Gaussians、Spiking GS、结合版本")
    parser.add_argument("--dataset", type=str, default="D-NeRF", 
                       choices=["D-NeRF", "DTU"], 
                       help="数据集名称: D-NeRF (动态场景) 或 DTU (静态场景，有GT mesh)")
    parser.add_argument("--scene", type=str, default="hook", help="场景名称")
    parser.add_argument("--iterations", type=int, default=20000, help="训练迭代次数")
    parser.add_argument("--quick-test", action="store_true", 
                       help="快速测试模式：设置迭代次数为1000，用于debug和快速验证环境")
    parser.add_argument("--skip-original", action="store_true", help="跳过原始版本训练（如果已完成）")
    parser.add_argument("--skip-modified", action="store_true", help="跳过修改版本训练（如果已完成）")
    parser.add_argument("--skip-spiking-gs", action="store_true", help="跳过 Spiking GS 训练（如果已完成）")
    parser.add_argument("--skip-all-training", action="store_true", help="跳过所有训练，只对比已有结果")
    parser.add_argument("--original-dir", type=str, default=None, help="原始版本目录路径")
    parser.add_argument("--modified-dir", type=str, default=None, help="修改版本目录路径")
    parser.add_argument("--spiking-gs-dir", type=str, default=None, help="Spiking GS 目录路径")
    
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
    
    # 使用自定义路径或默认路径
    if args.original_dir:
        original_dir = Path(args.original_dir)
    else:
        original_dir = ORIGINAL_DIR
    
    if args.modified_dir:
        modified_dir = Path(args.modified_dir)
    else:
        modified_dir = MODIFIED_DIR
    
    if args.spiking_gs_dir:
        spiking_gs_dir = Path(args.spiking_gs_dir)
    else:
        spiking_gs_dir = SPIKING_GS_DIR
    
    # 检查目录是否存在
    if not original_dir.exists():
        print(f"警告: 原始版本目录不存在: {original_dir}")
        print("将跳过原始版本训练")
        args.skip_original = True
    
    if not modified_dir.exists():
        print(f"错误: 修改版本目录不存在: {modified_dir}")
        return
    
    if not spiking_gs_dir.exists():
        print(f"警告: Spiking GS 目录不存在: {spiking_gs_dir}")
        print("将跳过 Spiking GS 训练")
        args.skip_spiking_gs = True
    
    print(f"原始版本目录: {original_dir}")
    print(f"Spiking GS 目录: {spiking_gs_dir}")
    print(f"结合版本目录: {modified_dir}")
    print(f"\n控制变量:")
    print(f"  数据集: {args.dataset}/{args.scene}")
    print(f"  迭代次数: {args.iterations}")
    print(f"  评估指标: PSNR, SSIM, LPIPS, Chamfer Distance, #G, Training Time")
    
    # 如果设置了跳过所有训练，则设置所有跳过标志
    if args.skip_all_training:
        args.skip_original = True
        args.skip_modified = True
        args.skip_spiking_gs = True
        print("\n⚠️  跳过所有训练，只对比已有结果")
    
    # 运行原始版本训练
    original_result = None
    original_metrics = None
    original_time = None
    
    if not args.skip_original:
        original_result = run_training(
            original_dir,
            args.dataset,
            args.scene,
            args.iterations,
            "original"
        )
        
        if original_result["success"]:
            # 提取指标
            original_output = original_dir / original_result["output_path"]
            original_metrics = extract_metrics(original_output, args.iterations)
            if not original_metrics:
                original_metrics = parse_training_log(original_result["stdout"])
            # 提取训练时间
            original_time = extract_training_time(original_output)
        else:
            print(f"原始版本训练失败:")
            print(original_result["stderr"])
    else:
        print("跳过原始版本训练")
        # 尝试读取已有结果（包含数据集名称，避免不同数据集的结果互相覆盖）
        # 先尝试新格式（包含数据集名称）
        original_output = original_dir / f"output/{args.dataset}_{args.scene}_original"
        if not original_output.exists():
            # 如果新格式不存在，尝试旧格式（兼容性，用于 D-NeRF 的旧结果）
            original_output = original_dir / f"output/{args.scene}_original"
        original_metrics = extract_metrics(original_output, args.iterations)
        original_time = extract_training_time(original_output)
    
    # 运行 Spiking GS 训练
    spiking_gs_result = None
    spiking_gs_metrics = None
    spiking_gs_time = None
    
    if not args.skip_spiking_gs:
        spiking_gs_result = run_training(
            spiking_gs_dir,
            args.dataset,
            args.scene,
            args.iterations,
            "spiking_gs",
            project_type="spiking_gs"
        )
        
        if spiking_gs_result["success"]:
            # 提取指标
            spiking_gs_output = spiking_gs_dir / spiking_gs_result["output_path"]
            spiking_gs_metrics = extract_metrics(spiking_gs_output, args.iterations)
            if not spiking_gs_metrics:
                spiking_gs_metrics = parse_training_log(spiking_gs_result["stdout"])
            # 提取训练时间
            spiking_gs_time = extract_training_time(spiking_gs_output)
        else:
            print(f"Spiking GS 训练失败:")
            print(spiking_gs_result["stderr"])
    else:
        print("跳过 Spiking GS 训练")
        # 尝试读取已有结果（包含数据集名称，避免不同数据集的结果互相覆盖）
        # 先尝试新格式（包含数据集名称）
        spiking_gs_output = spiking_gs_dir / f"output/{args.dataset}_{args.scene}_spiking_gs"
        if not spiking_gs_output.exists():
            # 如果新格式不存在，尝试旧格式（兼容性，用于 D-NeRF 的旧结果）
            spiking_gs_output = spiking_gs_dir / f"output/{args.scene}_spiking_gs"
        spiking_gs_metrics = extract_metrics(spiking_gs_output, args.iterations)
        spiking_gs_time = extract_training_time(spiking_gs_output)
    
    # 运行修改版本训练
    modified_result = None
    modified_metrics = None
    modified_time = None
    
    if not args.skip_modified:
        modified_result = run_training(
            modified_dir,
            args.dataset,
            args.scene,
            args.iterations,
            "modified"
        )
        
        if modified_result["success"]:
            # 提取指标
            modified_output = modified_dir / modified_result["output_path"]
            modified_metrics = extract_metrics(modified_output, args.iterations)
            if not modified_metrics:
                modified_metrics = parse_training_log(modified_result["stdout"])
            # 提取训练时间
            modified_time = extract_training_time(modified_output)
        else:
            print(f"修改版本训练失败:")
            print(modified_result["stderr"])
    else:
        print("跳过修改版本训练")
        # 尝试读取已有结果（包含数据集名称，避免不同数据集的结果互相覆盖）
        # 先尝试新格式（包含数据集名称）
        modified_output = modified_dir / f"output/{args.dataset}_{args.scene}_modified"
        if not modified_output.exists():
            # 如果新格式不存在，尝试旧格式（兼容性，用于 D-NeRF 的旧结果）
            modified_output = modified_dir / f"output/{args.scene}_modified"
        modified_metrics = extract_metrics(modified_output, args.iterations)
        modified_time = extract_training_time(modified_output)
    
    # 对比结果（至少需要两个版本的结果）
    has_results = sum([
        bool(original_metrics or original_time),
        bool(spiking_gs_metrics or spiking_gs_time),
        bool(modified_metrics or modified_time)
    ]) >= 2
    
    if has_results:
        comparison = compare_results(
            original_result=original_result or {"success": True} if not args.skip_original else None,
            modified_result=modified_result or {"success": True} if not args.skip_modified else None,
            spiking_gs_result=spiking_gs_result or {"success": True} if not args.skip_spiking_gs else None,
            original_metrics=original_metrics,
            modified_metrics=modified_metrics,
            spiking_gs_metrics=spiking_gs_metrics,
            original_time=original_time,
            modified_time=modified_time,
            spiking_gs_time=spiking_gs_time
        )
        
        # 保存对比结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        comparison_file = BASE_DIR / f"comparison_{args.scene}_{timestamp}.json"
        with open(comparison_file, 'w') as f:
            json.dump(comparison, f, indent=2)
        print(f"\n对比结果已保存到: {comparison_file}")
    else:
        print("\n警告: 无法获取完整的对比结果")
        if not original_metrics:
            print("  - 原始版本指标缺失")
        if not modified_metrics:
            print("  - 修改版本指标缺失")

if __name__ == "__main__":
    main()

