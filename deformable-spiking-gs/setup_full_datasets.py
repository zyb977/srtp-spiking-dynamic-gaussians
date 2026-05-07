#!/usr/bin/env python3
"""
完整数据集设置脚本
用于解压和组织所有实验数据集
"""

import argparse
import os
import zipfile
from pathlib import Path


def setup_directories():
    """创建数据集目录结构"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # 创建各个数据集目录
    datasets = ["D-NeRF", "NeRF-DS", "HyperNeRF", "mipnerf360", 
                "tanks_and_temples", "deep_blending"]
    for dataset in datasets:
        (data_dir / dataset).mkdir(exist_ok=True)
    
    print("✅ 数据集目录结构已创建")


def extract_dataset(zip_path, extract_to, description):
    """解压数据集"""
    if not os.path.exists(zip_path):
        print(f"❌ 文件不存在: {zip_path}")
        return False
    
    print(f"📦 正在解压 {description}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"✅ {description} 解压完成")
        return True
    except Exception as e:
        print(f"❌ 解压失败 {description}: {e}")
        return False


def setup_datasets(downloads_dir="/home/zyb/Downloads"):
    """设置所有数据集"""
    downloads_path = Path(downloads_dir)
    
    # 检查下载目录
    if not downloads_path.exists():
        print(f"❌ 下载目录不存在: {downloads_dir}")
        return
    
    # 设置目录结构
    setup_directories()
    
    # 数据集映射 (下载文件名 -> 解压目标目录, 描述)
    dataset_mapping = {
        "data.zip": ("data/D-NeRF", "D-NeRF 合成数据集"),
        "NeRF-DS.dataset.zip": ("data/NeRF-DS", "NeRF-DS 真实世界数据集"),
        "360_v2.zip": ("data/mipnerf360", "MipNeRF360 数据集"),
        "360_extra_scenes.zip": ("data/mipnerf360_extra", "MipNeRF360 额外场景"),
        "tandt_db.zip": ("data/tanks_and_temples_db", 
                         "Tanks and Temples + Deep Blending")
    }
    
    # 解压数据集
    for zip_name, (target_dir, description) in dataset_mapping.items():
        zip_path = downloads_path / zip_name
        if zip_path.exists():
            extract_dataset(str(zip_path), target_dir, description)
        else:
            print(f"⚠️  文件不存在，跳过: {zip_name}")
    
    print("\n🎉 数据集设置完成！")
    print("\n📋 数据集结构:")
    print("data/")
    print("├── D-NeRF/          # 合成数据集 (hook, standup, trex, etc.)")
    print("├── NeRF-DS/         # 真实世界数据集 (as, basin, bell, etc.)")
    print("├── HyperNeRF/       # HyperNeRF 数据集 (interp, misc, vrig)")
    print("├── mipnerf360/      # MipNeRF360 数据集")
    print("├── tanks_and_temples/  # Tanks and Temples 数据集")
    print("└── deep_blending/   # Deep Blending 数据集")


def main():
    parser = argparse.ArgumentParser(description="设置完整的数据集")
    parser.add_argument("--downloads_dir", default="/home/zyb/Downloads", 
                        help="下载目录路径")
    parser.add_argument("--dry_run", action="store_true", 
                        help="仅检查文件，不实际解压")
    
    args = parser.parse_args()
    
    if args.dry_run:
        print("🔍 检查模式 - 仅列出可用的数据集文件:")
        downloads_path = Path(args.downloads_dir)
        dataset_files = [
            "data.zip", "NeRF-DS.dataset.zip", "360_v2.zip", 
            "360_extra_scenes.zip", "tandt_db.zip"
        ]
        
        for file in dataset_files:
            file_path = downloads_path / file
            status = "✅ 存在" if file_path.exists() else "❌ 不存在"
            print(f"  {file}: {status}")
    else:
        setup_datasets(args.downloads_dir)


if __name__ == "__main__":
    main() 