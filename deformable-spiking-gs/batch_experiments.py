#!/usr/bin/env python3
"""
批量实验脚本 - 运行所有数据集的训练和评估
"""

import argparse
import subprocess
import time
from pathlib import Path


def run_command(cmd, description):
    """运行命令并返回结果"""
    print(f"🚀 {description}")
    print(f"📝 命令: {' '.join(cmd)}")
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
        elapsed_time = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ {description} 完成 - 耗时: {elapsed_time:.1f}s")
            return True
        else:
            print(f"❌ {description} 失败")
            return False
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"❌ {description} 异常: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="批量运行实验")
    parser.add_argument("--dataset", default="D-NeRF", 
                        choices=["D-NeRF", "NeRF-DS", "HyperNeRF"],
                        help="数据集名称")
    parser.add_argument("--scene", default="hook", help="场景名称")
    parser.add_argument("--output_base", default="output/batch_exp",
                        help="输出基础目录")
    
    args = parser.parse_args()
    
    # 定义数据集配置
    datasets = {
        "D-NeRF": {
            "scenes": ["hook", "standup", "trex", "hell", "jump", 
                       "lego", "mutant", "bouncing"],
            "base_path": "data/D-NeRF",
            "train_args": ["--eval", "--is_blender", "--iterations", "20000"],
            "render_args": ["--is_blender"]
        },
        "NeRF-DS": {
            "scenes": ["as", "basin", "bell", "cup", "plate", "press", 
                       "sieve"],
            "base_path": "data/NeRF-DS", 
            "train_args": ["--eval", "--iterations", "20000"],
            "render_args": []
        },
        "HyperNeRF": {
            "scenes": ["interp", "misc", "vrig"],
            "base_path": "data/HyperNeRF",
            "train_args": ["--eval", "--iterations", "20000"],
            "render_args": []
        }
    }
    
    dataset_config = datasets[args.dataset]
    scenes = [args.scene] if args.scene != "all" else dataset_config["scenes"]
    
    print("🎯 开始批量实验")
    print(f"📊 数据集: {args.dataset}")
    print(f"🎬 场景: {scenes}")
    print("=" * 50)
    
    for scene in scenes:
        scene_path = Path(dataset_config["base_path"]) / scene
        if not scene_path.exists():
            print(f"⚠️  跳过不存在的场景: {scene_path}")
            continue
        
        # 标准版本
        output_std = f"{args.output_base}/{args.dataset}/{scene}_standard"
        train_cmd = (["python", "train.py", "-s", str(scene_path), 
                     "-m", output_std] + dataset_config["train_args"])
        
        if run_command(train_cmd, f"训练 {scene} (标准版本)"):
            # 渲染
            render_cmd = (["python", "render.py", "-s", str(scene_path),
                          "-m", output_std, "--mode", "render"] + 
                         dataset_config["render_args"])
            
            if run_command(render_cmd, f"渲染 {scene} (标准版本)"):
                # 评估
                eval_cmd = ["python", "metrics.py", "-m", output_std]
                run_command(eval_cmd, f"评估 {scene} (标准版本)")
        
        # 6DoF版本
        output_6dof = f"{args.output_base}/{args.dataset}/{scene}_6dof"
        train_cmd_6dof = (["python", "train.py", "-s", str(scene_path),
                          "-m", output_6dof, "--is_6dof"] + 
                         dataset_config["train_args"])
        
        if run_command(train_cmd_6dof, f"训练 {scene} (6DoF版本)"):
            # 渲染
            render_cmd_6dof = (["python", "render.py", "-s", str(scene_path),
                               "-m", output_6dof, "--mode", "render"] +
                              dataset_config["render_args"])
            
            if run_command(render_cmd_6dof, f"渲染 {scene} (6DoF版本)"):
                # 评估
                eval_cmd_6dof = ["python", "metrics.py", "-m", output_6dof]
                run_command(eval_cmd_6dof, f"评估 {scene} (6DoF版本)")
    
    print("\n🎉 批量实验完成！")


if __name__ == "__main__":
    main() 