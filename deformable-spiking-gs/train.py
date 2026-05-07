#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
import time
import uuid
from argparse import ArgumentParser, Namespace
from random import randint

import torch
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import network_gui, render
from scene import DeformModel, GaussianModel, Scene
from utils.general_utils import get_linear_noise_func, safe_state
from utils.image_utils import psnr
from utils.loss_utils import kl_divergence, l1_loss, ssim

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations):
    # 记录训练开始时间
    training_start_time = time.time()
    
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    deform = DeformModel(dataset.is_blender, dataset.is_6dof)
    deform.train_setting(opt)

    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    
    # 用于统计总迭代时间（不包括评估和保存）
    total_iteration_time = 0.0
    iteration_count = 0

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    best_psnr = 0.0
    best_iteration = 0
    progress_bar = tqdm(range(opt.iterations), desc="Training progress")
    smooth_term = get_linear_noise_func(lr_init=0.1, lr_final=1e-15, lr_delay_mult=0.01, max_steps=20000)
    for iteration in range(1, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.do_shs_python, pipe.do_cov_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2,
                                                                                                               0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()

        total_frame = len(viewpoint_stack)
        time_interval = 1 / total_frame

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device()
        fid = viewpoint_cam.fid

        if iteration < opt.warm_up:
            d_xyz, d_rotation, d_scaling = 0.0, 0.0, 0.0
        else:
            N = gaussians.get_xyz.shape[0]
            time_input = fid.unsqueeze(0).expand(N, -1)

            ast_noise = 0 if dataset.is_blender else torch.randn(1, 1, device='cuda').expand(N, -1) * time_interval * smooth_term(iteration)
            d_xyz, d_rotation, d_scaling = deform.step(gaussians.get_xyz.detach(), time_input + ast_noise)

        # Render
        render_pkg_re = render(viewpoint_cam, gaussians, pipe, background, d_xyz, d_rotation, d_scaling, dataset.is_6dof)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg_re["render"], render_pkg_re[
            "viewspace_points"], render_pkg_re["visibility_filter"], render_pkg_re["radii"]
        # depth = render_pkg_re["depth"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss.backward()

        iter_end.record()
        
        # 累计迭代时间（不包括评估和保存时间）
        torch.cuda.synchronize()
        iter_time = iter_start.elapsed_time(iter_end) / 1000.0  # 转换为秒
        total_iteration_time += iter_time
        iteration_count += 1

        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device('cpu')

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Keep track of max radii in image-space for pruning
            gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                 radii[visibility_filter])

            # Log and save
            cur_psnr = training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                                       testing_iterations, scene, render, (pipe, background), deform,
                                       dataset.load2gpu_on_the_fly, dataset.is_6dof)
            if iteration in testing_iterations:
                if cur_psnr.item() > best_psnr:
                    best_psnr = cur_psnr.item()
                    best_iteration = iteration

            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                deform.save_weights(args.model_path, iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)

                if iteration % opt.opacity_reset_interval == 0 or (
                        dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                # ---------- Debug: monitor opacity threshold & gating effect ----------
                if iteration % 100 == 0:
                    th_val = gaussians.opacity_th.item()
                    th_grad = (
                        gaussians.opacity_th.grad.item()
                        if gaussians.opacity_th.grad is not None
                        else 0.0
                    )
                    
                    # 获取原始和处理后的 opacity 统计
                    raw_opacity = torch.sigmoid(gaussians._opacity)
                    
                    # 计算各种统计指标
                    raw_mean = raw_opacity.mean().item()
                    raw_std = raw_opacity.std().item()
                    raw_min = raw_opacity.min().item()
                    raw_max = raw_opacity.max().item()
                    
                    above_th_count = (raw_opacity > th_val).sum().item()
                    above_th_ratio = above_th_count / raw_opacity.numel()
                    
                    # 安全获取 gated_opacity
                    try:
                        gated_opacity = gaussians.get_opacity
                        if gated_opacity is not None:
                            active_count = (gated_opacity > 0).sum().item()
                            active_ratio = active_count / gated_opacity.numel()
                            gated_mean = gated_opacity.mean().item()
                            gated_nonzero = active_count
                        else:
                            active_ratio = 0.0
                            gated_mean = 0.0
                            gated_nonzero = 0
                    except Exception as e:
                        print(f"Error getting gated opacity: {e}")
                        active_ratio = 0.0
                        gated_mean = 0.0
                        gated_nonzero = 0
                    
                    print(f"[Debug {iteration}] opacity_th={th_val:.4f}, grad={th_grad:+.3e}")
                    print(f"  Raw opacity: mean={raw_mean:.4f}, std={raw_std:.4f}, min={raw_min:.4f}, max={raw_max:.4f}")
                    print(f"  Above threshold: {above_th_count}/{raw_opacity.numel()} ({above_th_ratio:.3f})")
                    print(f"  Active after gating: {gated_nonzero}/{raw_opacity.numel()} ({active_ratio:.3f}), mean={gated_mean:.4f}")

                    if tb_writer:
                        tb_writer.add_scalar("opacity_th/value", th_val, iteration)
                        tb_writer.add_scalar("opacity_th/grad", th_grad, iteration)
                        tb_writer.add_scalar("opacity/raw_mean", raw_mean, iteration)
                        tb_writer.add_scalar("opacity/raw_std", raw_std, iteration)
                        tb_writer.add_scalar("opacity/above_th_ratio", above_th_ratio, iteration)
                        tb_writer.add_scalar("opacity/active_ratio", active_ratio, iteration)
                        tb_writer.add_scalar("opacity/gated_mean", gated_mean, iteration)
                # --------------------------------------------------------------------
                
                gaussians.optimizer.step()
                gaussians.update_learning_rate(iteration)
                deform.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                deform.optimizer.zero_grad()
                deform.update_learning_rate(iteration)

    # 记录训练结束时间
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    
    # 计算平均迭代时间
    avg_iter_time = total_iteration_time / iteration_count if iteration_count > 0 else 0.0
    avg_iter_speed = 1.0 / avg_iter_time if avg_iter_time > 0 else 0.0
    
    # 打印训练时间统计
    print("\n" + "="*60)
    print("训练时间统计:")
    print("="*60)
    print(f"总训练时间: {total_training_time:.2f} 秒 ({total_training_time/60:.2f} 分钟)")
    print(f"平均每次迭代时间: {avg_iter_time*1000:.2f} ms")
    print(f"平均训练速度: {avg_iter_speed:.2f} it/s")
    print(f"总迭代次数: {iteration_count}")
    print("="*60)
    print("Best PSNR = {} in Iteration {}".format(best_psnr, best_iteration))
    
    # 将训练时间信息保存到文件
    time_log_path = os.path.join(dataset.model_path, "training_time.txt")
    with open(time_log_path, 'w') as f:
        f.write("训练时间统计\n")
        f.write("="*60 + "\n")
        f.write(f"总训练时间: {total_training_time:.2f} 秒 ({total_training_time/60:.2f} 分钟)\n")
        f.write(f"平均每次迭代时间: {avg_iter_time*1000:.2f} ms\n")
        f.write(f"平均训练速度: {avg_iter_speed:.2f} it/s\n")
        f.write(f"总迭代次数: {iteration_count}\n")
        f.write(f"最佳 PSNR: {best_psnr:.4f} (迭代 {best_iteration})\n")
        f.write("="*60 + "\n")
    
    if tb_writer:
        tb_writer.add_scalar('training/total_time_seconds', total_training_time, opt.iterations)
        tb_writer.add_scalar('training/avg_iter_time_ms', avg_iter_time * 1000, opt.iterations)
        tb_writer.add_scalar('training/avg_speed_its_per_sec', avg_iter_speed, opt.iterations)


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene: Scene, renderFunc,
                    renderArgs, deform, load2gpu_on_the_fly, is_6dof=False):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    test_psnr = 0.0
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train',
                               'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in
                                           range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                # 限制验证图像数量，避免内存不足
                max_val_images = 10  # 最多验证 10 张图像
                val_cameras = config['cameras'][:max_val_images] if len(config['cameras']) > max_val_images else config['cameras']
                
                # 使用列表收集图像，避免内存累积
                images_list = []
                gts_list = []
                for idx, viewpoint in enumerate(val_cameras):
                    if load2gpu_on_the_fly:
                        viewpoint.load2device()
                    fid = viewpoint.fid
                    xyz = scene.gaussians.get_xyz
                    time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                    d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs, d_xyz, d_rotation, d_scaling, is_6dof)["render"],
                        0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    
                    # 立即移到 CPU，避免 GPU 内存累积
                    images_list.append(image.unsqueeze(0).cpu())
                    gts_list.append(gt_image.unsqueeze(0).cpu())

                    if load2gpu_on_the_fly:
                        viewpoint.load2device('cpu')
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name),
                                             image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name),
                                                 gt_image[None], global_step=iteration)
                    
                    # 清理中间变量，释放内存
                    del image, gt_image, d_xyz, d_rotation, d_scaling
                    torch.cuda.empty_cache()

                # 在 CPU 上拼接，然后移到 GPU 计算指标
                images = torch.cat(images_list, dim=0).cuda()
                gts = torch.cat(gts_list, dim=0).cuda()
                del images_list, gts_list
                torch.cuda.empty_cache()

                l1_test = l1_loss(images, gts)
                psnr_test = psnr(images, gts).mean()
                del images, gts
                torch.cuda.empty_cache()
                if config['name'] == 'test' or len(validation_configs[0]['cameras']) == 0:
                    test_psnr = psnr_test
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

    return test_psnr


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int,
                        default=[5000, 6000, 7_000] + list(range(10000, 40001, 1000)))
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 10_000, 20_000, 30_000, 40000])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations)

    # All done
    print("\nTraining complete.")
