"""
几何结构评估指标
包括 Chamfer distance、高斯点数量等结构相关指标
"""

import torch
import numpy as np
from pathlib import Path
from plyfile import PlyData
from typing import Optional, Tuple


def count_gaussians_from_ply(ply_path: Path) -> int:
    """从 PLY 文件读取高斯点数量"""
    try:
        plydata = PlyData.read(str(ply_path))
        return len(plydata.elements[0])
    except Exception as e:
        print(f"警告: 无法读取 PLY 文件 {ply_path}: {e}")
        return 0


def count_gaussians_from_model(gaussian_model) -> int:
    """从 GaussianModel 对象获取高斯点数量"""
    try:
        return gaussian_model.get_xyz.shape[0]
    except:
        return 0


def chamfer_distance(points1: torch.Tensor, points2: torch.Tensor) -> float:
    """
    计算两个点云之间的 Chamfer distance
    
    Args:
        points1: (N1, 3) 第一个点云
        points2: (N2, 3) 第二个点云
    
    Returns:
        Chamfer distance (标量)
    """
    # 确保在 GPU 上
    if not points1.is_cuda:
        points1 = points1.cuda()
    if not points2.is_cuda:
        points2 = points2.cuda()
    
    # 计算 points1 中每个点到 points2 的最近距离
    # 使用广播计算所有点对之间的距离
    dist_matrix = torch.cdist(points1, points2)  # (N1, N2)
    min_dist_1_to_2 = dist_matrix.min(dim=1)[0]  # (N1,)
    
    # 计算 points2 中每个点到 points1 的最近距离
    min_dist_2_to_1 = dist_matrix.min(dim=0)[0]  # (N2,)
    
    # Chamfer distance = mean(min_dist_1_to_2) + mean(min_dist_2_to_1)
    chamfer_dist = min_dist_1_to_2.mean() + min_dist_2_to_1.mean()
    
    return chamfer_dist.item()


def chamfer_distance_from_ply(ply_path1: Path, ply_path2: Path) -> Optional[float]:
    """
    从两个 PLY 文件计算 Chamfer distance
    
    Args:
        ply_path1: 第一个点云 PLY 文件路径
        ply_path2: 第二个点云 PLY 文件路径（通常是 ground truth）
    
    Returns:
        Chamfer distance，如果失败则返回 None
    """
    try:
        # 读取 PLY 文件
        ply1 = PlyData.read(str(ply_path1))
        ply2 = PlyData.read(str(ply_path2))
        
        # 提取点坐标
        points1 = np.stack([
            np.asarray(ply1.elements[0]["x"]),
            np.asarray(ply1.elements[0]["y"]),
            np.asarray(ply1.elements[0]["z"])
        ], axis=1)
        
        points2 = np.stack([
            np.asarray(ply2.elements[0]["x"]),
            np.asarray(ply2.elements[0]["y"]),
            np.asarray(ply2.elements[0]["z"])
        ], axis=1)
        
        # 转换为 torch tensor
        points1_tensor = torch.tensor(points1, dtype=torch.float32, device="cuda")
        points2_tensor = torch.tensor(points2, dtype=torch.float32, device="cuda")
        
        # 计算 Chamfer distance
        return chamfer_distance(points1_tensor, points2_tensor)
    
    except Exception as e:
        print(f"警告: 计算 Chamfer distance 失败: {e}")
        return None


def extract_gaussian_statistics(output_dir: Path, iteration: int = -1) -> dict:
    """
    从训练输出目录提取高斯点统计信息
    
    Args:
        output_dir: 输出目录路径
        iteration: 迭代次数，-1 表示使用最新的
    
    Returns:
        包含统计信息的字典
    """
    stats = {
        "num_gaussians": 0,
        "ply_file": None,
        "ply_size_mb": 0.0,
    }
    
    try:
        point_cloud_dir = output_dir / "point_cloud"
        
        if not point_cloud_dir.exists():
            return stats
        
        # 查找指定迭代的 PLY 文件
        if iteration == -1:
            # 查找最新的迭代
            iter_dirs = [d for d in point_cloud_dir.iterdir() if d.is_dir() and d.name.startswith("iteration_")]
            if iter_dirs:
                iteration_dir = max(iter_dirs, key=lambda x: int(x.name.split("_")[1]))
            else:
                return stats
        else:
            iteration_dir = point_cloud_dir / f"iteration_{iteration}"
        
        ply_file = iteration_dir / "point_cloud.ply"
        
        if ply_file.exists():
            stats["ply_file"] = str(ply_file)
            stats["num_gaussians"] = count_gaussians_from_ply(ply_file)
            stats["ply_size_mb"] = ply_file.stat().st_size / (1024 * 1024)
    
    except Exception as e:
        print(f"警告: 提取高斯统计信息失败: {e}")
    
    return stats


def compute_chamfer_to_gt(output_dir: Path, gt_ply_path: Optional[Path] = None, 
                          iteration: int = -1) -> Optional[float]:
    """
    计算训练结果与 ground truth 之间的 Chamfer distance
    
    Args:
        output_dir: 训练输出目录
        gt_ply_path: Ground truth PLY 文件路径（如果为 None，尝试从 input.ply 读取）
        iteration: 迭代次数
    
    Returns:
        Chamfer distance，如果失败则返回 None
    """
    try:
        # 确定 ground truth PLY 路径
        if gt_ply_path is None:
            input_ply = output_dir / "input.ply"
            if input_ply.exists():
                gt_ply_path = input_ply
            else:
                print("警告: 未找到 ground truth PLY 文件")
                return None
        
        # 查找训练结果的 PLY 文件
        point_cloud_dir = output_dir / "point_cloud"
        if iteration == -1:
            iter_dirs = [d for d in point_cloud_dir.iterdir() if d.is_dir() and d.name.startswith("iteration_")]
            if iter_dirs:
                iteration_dir = max(iter_dirs, key=lambda x: int(x.name.split("_")[1]))
            else:
                return None
        else:
            iteration_dir = point_cloud_dir / f"iteration_{iteration}"
        
        result_ply = iteration_dir / "point_cloud.ply"
        
        if not result_ply.exists():
            return None
        
        # 计算 Chamfer distance
        return chamfer_distance_from_ply(result_ply, gt_ply_path)
    
    except Exception as e:
        print(f"警告: 计算 Chamfer distance 失败: {e}")
        return None

