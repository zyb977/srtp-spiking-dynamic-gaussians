"""
LOGs (Low-Opacity Gaussians) 统计工具
用于评估 Spiking GS 减少 LOPs 的效果
"""
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from plyfile import PlyData


def count_logs_from_opacity(opacity: torch.Tensor, threshold: float = 0.2) -> Dict[str, float]:
    """
    从 opacity tensor 统计 LOGs 数量
    
    Args:
        opacity: (N,) 或 (N, 1) 的不透明度张量
        threshold: LOGs 阈值，默认 0.2（论文中使用）
    
    Returns:
        包含统计信息的字典
    """
    # 确保是一维张量
    if opacity.dim() > 1:
        opacity = opacity.squeeze()
    
    num_total = opacity.shape[0]
    logs_mask = opacity < threshold
    num_logs = logs_mask.sum().item()
    num_high_opacity = num_total - num_logs
    
    logs_ratio = num_logs / num_total if num_total > 0 else 0.0
    high_opacity_ratio = 1.0 - logs_ratio
    
    return {
        "num_logs": num_logs,
        "num_total": num_total,
        "num_high_opacity": num_high_opacity,
        "logs_ratio": logs_ratio,
        "high_opacity_ratio": high_opacity_ratio,
        "threshold": threshold
    }


def count_logs_from_ply(ply_path: Path, threshold: float = 0.2) -> Optional[Dict[str, float]]:
    """
    从 PLY 文件统计 LOGs 数量
    
    Args:
        ply_path: PLY 文件路径
        threshold: LOGs 阈值，默认 0.2
    
    Returns:
        包含统计信息的字典，如果失败则返回 None
    """
    try:
        plydata = PlyData.read(str(ply_path))
        vertex_data = plydata.elements[0]
        
        # 检查是否有 opacity 字段
        if "opacity" not in vertex_data.dtype.names:
            print(f"警告: PLY 文件 {ply_path} 没有 opacity 字段")
            return None
        
        opacity = np.asarray(vertex_data["opacity"])
        opacity_tensor = torch.tensor(opacity, dtype=torch.float32)
        
        return count_logs_from_opacity(opacity_tensor, threshold)
    
    except Exception as e:
        print(f"警告: 无法读取 PLY 文件 {ply_path}: {e}")
        return None


def evaluate_logs_statistics(model_path: Path, iteration: int = -1, 
                            threshold: float = 0.2) -> Optional[Dict[str, float]]:
    """
    评估模型的 LOGs 统计信息
    
    Args:
        model_path: 模型输出目录
        iteration: 迭代次数，-1 表示使用最新的
        threshold: LOGs 阈值，默认 0.2
    
    Returns:
        包含统计信息的字典，如果失败则返回 None
    """
    try:
        point_cloud_dir = model_path / "point_cloud"
        
        if not point_cloud_dir.exists():
            return None
        
        # 查找指定迭代的 PLY 文件
        if iteration == -1:
            iter_dirs = [d for d in point_cloud_dir.iterdir() 
                        if d.is_dir() and d.name.startswith("iteration_")]
            if not iter_dirs:
                return None
            iteration_dir = max(iter_dirs, key=lambda x: int(x.name.split("_")[1]))
        else:
            iteration_dir = point_cloud_dir / f"iteration_{iteration}"
        
        ply_path = iteration_dir / "point_cloud.ply"
        
        if not ply_path.exists():
            return None
        
        return count_logs_from_ply(ply_path, threshold)
    
    except Exception as e:
        print(f"警告: 评估 LOGs 统计信息失败: {e}")
        return None


def compare_logs_statistics(model_paths: Dict[str, Path], iteration: int = -1,
                           threshold: float = 0.2) -> Dict[str, Dict[str, float]]:
    """
    对比多个模型的 LOGs 统计信息
    
    Args:
        model_paths: 模型名称到路径的映射
        iteration: 迭代次数
        threshold: LOGs 阈值
    
    Returns:
        每个模型的统计信息字典
    """
    results = {}
    
    for name, path in model_paths.items():
        stats = evaluate_logs_statistics(path, iteration, threshold)
        if stats:
            results[name] = stats
        else:
            print(f"警告: 无法获取 {name} 的 LOGs 统计信息")
    
    return results


def print_logs_comparison(results: Dict[str, Dict[str, float]]):
    """
    打印 LOGs 对比结果
    
    Args:
        results: compare_logs_statistics 的返回结果
    """
    print("\n" + "="*80)
    print("LOGs (Low-Opacity Gaussians) 统计对比")
    print("="*80)
    print(f"{'模型':<20} {'总Gaussians':<15} {'LOGs数量':<15} {'LOGs比例':<15} {'高不透明度比例':<15}")
    print("-"*80)
    
    for name, stats in results.items():
        print(f"{name:<20} {stats['num_total']:<15} {stats['num_logs']:<15} "
              f"{stats['logs_ratio']*100:.2f}%{'':<10} {stats['high_opacity_ratio']*100:.2f}%")
    
    print("="*80)
    
    # 计算改进百分比
    if len(results) >= 2:
        baseline_name = list(results.keys())[0]
        baseline_logs_ratio = results[baseline_name]['logs_ratio']
        
        print(f"\n相对于 {baseline_name} 的改进:")
        for name, stats in results.items():
            if name != baseline_name:
                improvement = (baseline_logs_ratio - stats['logs_ratio']) / baseline_logs_ratio * 100
                print(f"  {name}: LOGs 比例 {'减少' if improvement > 0 else '增加'} {abs(improvement):.2f}%")

