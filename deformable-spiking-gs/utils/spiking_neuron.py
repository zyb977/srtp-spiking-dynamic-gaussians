import torch


class SpikingNeuron(torch.autograd.Function):
    """Integrate-and-Fire 神经元。

    前向：做硬阈值裁剪；
    反向：阈值参数可学习。"""

    @staticmethod
    def forward(ctx, input, thresh):
        # Boolean mask for spikes
        out = (input >= thresh).float()
        # 保存张量供 backward 使用
        ctx.save_for_backward(input, out, thresh)
        # 硬阈值：input >= thresh 时保留原值，否则为 0
        result = input * out
        return result

    @staticmethod
    def backward(ctx, grad_output):
        input, out, thresh = ctx.saved_tensors
        grad_input = grad_output.clone()

        # 对输入的梯度：仅在产生 spike 的位置反向传播
        grad = grad_input * out

        # 对阈值的梯度：基于激活比例的自适应调整
        n_active = out.sum()
        n_total = out.numel()
        active_ratio = n_active / n_total if n_total > 0 else 0.0
        
        # 目标激活比例：约 20-80%，这样既能过滤低质量高斯，又保持足够的渲染质量
        target_ratio = 0.3  # 目标激活比例
        
        # 使用平滑的梯度函数，而不是分段常数
        ratio_diff = active_ratio - target_ratio
        
        # 基于偏差的连续梯度计算
        # 使用 tanh 函数使梯度更平滑
        grad_scale = torch.tanh(torch.tensor(ratio_diff * 10.0))  # 放大10倍使响应更敏感
        base_grad = grad_scale * 0.002  # 基础梯度幅度
        
        # 安全检查：防止阈值超出 sigmoid 的有效范围
        thresh_val = thresh.item()
        
        # 如果阈值过高（接近1.0），强制给正梯度降低阈值
        if thresh_val > 0.95:
            safety_grad = 0.01  # 强制下降梯度
            grad_Vth = torch.tensor(
                safety_grad, device=thresh.device, dtype=thresh.dtype)
        # 如果阈值过低（接近0.0），强制给负梯度提高阈值  
        elif thresh_val < 0.05:
            safety_grad = -0.01  # 强制上升梯度
            grad_Vth = torch.tensor(
                safety_grad, device=thresh.device, dtype=thresh.dtype)
        # 如果激活比例过低（可能导致渲染问题），强制降低阈值
        elif active_ratio < 0.01:
            emergency_grad = 0.005  # 紧急降低阈值
            grad_Vth = torch.tensor(
                emergency_grad, device=thresh.device, dtype=thresh.dtype)
        else:
            # 正常情况：使用平滑梯度
            grad_Vth = torch.tensor(
                base_grad, device=thresh.device, dtype=thresh.dtype)

        # 返回与 forward 输入数量一致的梯度
        return grad, grad_Vth


class SurrGrad(torch.autograd.Function):
    """Surrogate-gradient 版本，与 ``SpikingNeuron`` 相同实现。

    用于实验对比。"""

    @staticmethod
    def forward(ctx, input, thresh):
        out = (input >= thresh).float()
        ctx.save_for_backward(input, out, thresh)
        result = input * out
        return result

    @staticmethod
    def backward(ctx, grad_output):
        input, out, thresh = ctx.saved_tensors
        grad_input = grad_output.clone()

        n_active = out.sum()
        n_total = out.numel()
        active_ratio = n_active / n_total if n_total > 0 else 0.0
        
        target_ratio = 0.3
        ratio_diff = active_ratio - target_ratio
        grad_scale = torch.tanh(torch.tensor(ratio_diff * 10.0))
        base_grad = grad_scale * 0.002
        
        thresh_val = thresh.item()
        
        if thresh_val > 0.95:
            grad_Vth = torch.tensor(
                0.01, device=thresh.device, dtype=thresh.dtype)
        elif thresh_val < 0.05:
            grad_Vth = torch.tensor(
                -0.01, device=thresh.device, dtype=thresh.dtype)
        elif active_ratio < 0.01:
            grad_Vth = torch.tensor(
                0.005, device=thresh.device, dtype=thresh.dtype)
        else:
            grad_Vth = torch.tensor(
                base_grad, device=thresh.device, dtype=thresh.dtype)
        
        return grad_input * out, grad_Vth 