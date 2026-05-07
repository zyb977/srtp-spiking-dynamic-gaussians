import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.time_utils import DeformNetwork
import os
from utils.system_utils import searchForMaxIteration
from utils.general_utils import get_expon_lr_func


class DeformModel:
    def __init__(self, is_blender=False, is_6dof=False):
        self.deform = DeformNetwork(is_blender=is_blender, is_6dof=is_6dof).cuda()
        self.optimizer = None
        self.spatial_lr_scale = 5

    def step(self, xyz, time_emb):
        return self.deform(xyz, time_emb)

    def train_setting(self, training_args):
        l = [
            {'params': list(self.deform.parameters()),
             'lr': training_args.position_lr_init * self.spatial_lr_scale,
             "name": "deform"}
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.deform_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                       lr_final=training_args.position_lr_final,
                                                       lr_delay_mult=training_args.position_lr_delay_mult,
                                                       max_steps=training_args.deform_lr_max_steps)

    def save_weights(self, model_path, iteration):
        out_weights_path = os.path.join(model_path, "deform/iteration_{}".format(iteration))
        os.makedirs(out_weights_path, exist_ok=True)
        torch.save(self.deform.state_dict(), os.path.join(out_weights_path, 'deform.pth'))

    def load_weights(self, model_path, iteration=-1):
        if iteration == -1:
            loaded_iter = searchForMaxIteration(os.path.join(model_path, "deform"))
        else:
            loaded_iter = iteration
        weights_path = os.path.join(model_path, "deform/iteration_{}/deform.pth".format(loaded_iter))
        
        # 加载权重文件
        state_dict = torch.load(weights_path, map_location='cuda')
        
        # 检查权重文件格式，自动适配
        has_gaussian_warp = 'gaussian_warp.weight' in state_dict
        has_branch_w = 'branch_w.weight' in state_dict
        
        # 如果权重文件格式与当前模型不匹配，需要调整
        if has_gaussian_warp and not has_branch_w:
            # 权重文件是 is_6dof=False 格式，但当前模型可能是 is_6dof=True
            # 需要确保模型结构与权重文件匹配
            if self.deform.is_6dof:
                # 如果当前模型是 is_6dof=True，但权重是 is_6dof=False，需要重新初始化模型
                print(f"警告: 权重文件格式 (is_6dof=False) 与当前模型 (is_6dof=True) 不匹配。")
                print(f"正在重新初始化模型以匹配权重文件格式...")
                # 重新创建模型以匹配权重文件
                is_blender = self.deform.is_blender
                self.deform = DeformNetwork(is_blender=is_blender, is_6dof=False).cuda()
        elif has_branch_w and not has_gaussian_warp:
            # 权重文件是 is_6dof=True 格式，但当前模型可能是 is_6dof=False
            if not self.deform.is_6dof:
                print(f"警告: 权重文件格式 (is_6dof=True) 与当前模型 (is_6dof=False) 不匹配。")
                print(f"正在重新初始化模型以匹配权重文件格式...")
                # 重新创建模型以匹配权重文件
                is_blender = self.deform.is_blender
                self.deform = DeformNetwork(is_blender=is_blender, is_6dof=True).cuda()
        
        # 加载权重（使用 strict=False 以允许部分匹配）
        try:
            self.deform.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            # 如果严格加载失败，尝试部分加载
            print(f"警告: 严格加载权重失败，尝试部分加载: {e}")
            model_dict = self.deform.state_dict()
            # 过滤掉不匹配的键
            filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
            model_dict.update(filtered_dict)
            self.deform.load_state_dict(model_dict)
            print(f"成功加载 {len(filtered_dict)}/{len(state_dict)} 个权重参数")

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "deform":
                lr = self.deform_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr
