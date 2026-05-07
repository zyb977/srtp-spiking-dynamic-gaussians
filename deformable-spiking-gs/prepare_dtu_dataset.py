#!/usr/bin/env python3
"""
准备 DTU 数据集供 Deformable-3D-Gaussians 使用

Deformable-3D-Gaussians 需要 cameras_sphere.npz 文件来识别 DTU 数据集。
Spiking GS 的 DTU 数据有 cameras.npz，我们需要创建 cameras_sphere.npz 或创建符号链接。
"""
import os
import sys
from pathlib import Path
import numpy as np
import shutil

SPIKING_GS_DTU_DIR = Path("/media/zyb/resource/SRTP/SpikingGS/data/2ddtu")
DEFORMABLE_DTU_DIR = Path("/media/zyb/resource/SRTP/Deformable-3D-Gaussians/data/DTU")
ORIGINAL_DEFORMABLE_DTU_DIR = Path("/media/zyb/resource/SRTP/Deformable-3D-Gaussians_old/data/DTU")


def prepare_dtu_scene(scene_name: str, prepare_original=True):
    """
    为单个 DTU 场景准备数据
    
    Args:
        scene_name: 场景名称，如 "scan105"
        prepare_original: 是否也为原始版本准备数据
    """
    spiking_scene_path = SPIKING_GS_DTU_DIR / scene_name
    deformable_scene_path = DEFORMABLE_DTU_DIR / scene_name
    original_scene_path = ORIGINAL_DEFORMABLE_DTU_DIR / scene_name if prepare_original else None
    
    if not spiking_scene_path.exists():
        print(f"❌ Spiking GS 的 DTU 场景不存在: {spiking_scene_path}")
        return False
    
    print(f"\n准备 DTU 场景: {scene_name}")
    print(f"源路径: {spiking_scene_path}")
    print(f"目标路径: {deformable_scene_path}")
    
    # 创建目标目录
    deformable_scene_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 检查是否已经存在
    if deformable_scene_path.exists():
        print(f"⚠️  目标路径已存在: {deformable_scene_path}")
        # 非交互模式下自动删除并重新创建
        try:
            if deformable_scene_path.is_symlink():
                deformable_scene_path.unlink()
            else:
                shutil.rmtree(deformable_scene_path)
            print("已删除现有路径，将重新创建")
        except Exception as e:
            print(f"⚠️  删除现有路径失败: {e}")
            print("跳过此场景")
            return False
    
    # 创建符号链接（推荐，节省空间）
    try:
        deformable_scene_path.symlink_to(spiking_scene_path)
        print(f"✅ 创建符号链接成功: {deformable_scene_path} -> {spiking_scene_path}")
    except Exception as e:
        print(f"⚠️  创建符号链接失败: {e}")
        print("尝试复制数据...")
        shutil.copytree(spiking_scene_path, deformable_scene_path)
        print(f"✅ 复制数据成功")
    
    # 检查 cameras.npz 是否存在
    cameras_npz = deformable_scene_path / "cameras.npz"
    cameras_sphere_npz = deformable_scene_path / "cameras_sphere.npz"
    
    if cameras_npz.exists() and not cameras_sphere_npz.exists():
        print(f"创建 cameras_sphere.npz 符号链接...")
        try:
            cameras_sphere_npz.symlink_to(cameras_npz)
            print(f"✅ 创建 cameras_sphere.npz 符号链接成功")
        except Exception as e:
            print(f"⚠️  创建 cameras_sphere.npz 符号链接失败: {e}")
            print("尝试复制文件...")
            shutil.copy2(cameras_npz, cameras_sphere_npz)
            print(f"✅ 复制 cameras_sphere.npz 成功")
    
    # 验证关键文件
    required_files = ["cameras_sphere.npz", "images", "mask"]
    all_exist = True
    for file_name in required_files:
        file_path = deformable_scene_path / file_name
        if file_path.exists():
            print(f"✅ {file_name} 存在")
        else:
            print(f"❌ {file_name} 不存在")
            all_exist = False
    
    # 为原始版本准备数据（如果启用）
    if prepare_original and original_scene_path:
        print(f"\n为原始版本准备 DTU 场景: {scene_name}")
        original_scene_path.parent.mkdir(parents=True, exist_ok=True)
        
        if original_scene_path.exists():
            if original_scene_path.is_symlink():
                original_scene_path.unlink()
            else:
                print(f"⚠️  原始版本目标路径已存在: {original_scene_path}")
                # 非交互模式下自动删除
                try:
                    shutil.rmtree(original_scene_path)
                except:
                    pass
        
        try:
            original_scene_path.symlink_to(spiking_scene_path)
            print(f"✅ 创建原始版本符号链接成功: {original_scene_path} -> {spiking_scene_path}")
        except Exception as e:
            print(f"⚠️  创建原始版本符号链接失败: {e}")
            print("尝试复制数据...")
            try:
                shutil.copytree(spiking_scene_path, original_scene_path)
                print(f"✅ 复制原始版本数据成功")
            except Exception as e2:
                print(f"❌ 复制原始版本数据失败: {e2}")
                return all_exist
        
        # 创建 cameras_sphere.npz 符号链接
        original_cameras_sphere = original_scene_path / "cameras_sphere.npz"
        original_cameras_npz = original_scene_path / "cameras.npz"
        
        if original_cameras_npz.exists() and not original_cameras_sphere.exists():
            try:
                original_cameras_sphere.symlink_to(original_cameras_npz)
                print(f"✅ 创建原始版本 cameras_sphere.npz 符号链接成功")
            except Exception as e:
                print(f"⚠️  创建原始版本 cameras_sphere.npz 符号链接失败: {e}")
                try:
                    shutil.copy2(original_cameras_npz, original_cameras_sphere)
                    print(f"✅ 复制原始版本 cameras_sphere.npz 成功")
                except Exception as e2:
                    print(f"❌ 复制原始版本 cameras_sphere.npz 失败: {e2}")
        
        # 验证原始版本关键文件
        print("\n验证原始版本关键文件:")
        for file_name in required_files:
            file_path = original_scene_path / file_name
            if file_path.exists():
                print(f"✅ {file_name} 存在")
            else:
                print(f"❌ {file_name} 不存在")
                all_exist = False
    
    return all_exist


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="准备 DTU 数据集")
    parser.add_argument("--scene", type=str, default=None, 
                       help="场景名称（如 scan105），如果不指定则准备所有场景")
    parser.add_argument("--list", action="store_true", 
                       help="列出所有可用的 DTU 场景")
    parser.add_argument("--skip-original", action="store_true",
                       help="跳过为原始版本准备数据")
    
    args = parser.parse_args()
    
    # 列出所有场景
    if args.list:
        print("可用的 DTU 场景:")
        if SPIKING_GS_DTU_DIR.exists():
            scenes = [d.name for d in SPIKING_GS_DTU_DIR.iterdir() 
                     if d.is_dir() and d.name.startswith("scan")]
            for scene in sorted(scenes):
                print(f"  - {scene}")
        else:
            print(f"❌ Spiking GS DTU 目录不存在: {SPIKING_GS_DTU_DIR}")
        return
    
    # 准备指定场景或所有场景
    if args.scene:
        scenes = [args.scene]
    else:
        if SPIKING_GS_DTU_DIR.exists():
            scenes = [d.name for d in SPIKING_GS_DTU_DIR.iterdir() 
                     if d.is_dir() and d.name.startswith("scan")]
        else:
            print(f"❌ Spiking GS DTU 目录不存在: {SPIKING_GS_DTU_DIR}")
            return
    
    print(f"准备 {len(scenes)} 个 DTU 场景...")
    if not args.skip_original:
        print("同时为原始版本准备数据")
    
    success_count = 0
    for scene in scenes:
        if prepare_dtu_scene(scene, prepare_original=not args.skip_original):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"完成: {success_count}/{len(scenes)} 个场景准备成功")
    print(f"{'='*60}")


if __name__ == "__main__":
    import argparse
    main()

