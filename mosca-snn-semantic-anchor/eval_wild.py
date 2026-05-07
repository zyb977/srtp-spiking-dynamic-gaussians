"""
从训练相机视角渲染并计算 PSNR / SSIM / LPIPS
用法:
  python eval_wild.py --ws ./demo/face --logdir ./demo/face/logs/face_fit_original_native_add3_xxx
"""
import argparse
import os, os.path as osp
import numpy as np
import cv2
import torch
import lpips
import imageio
from skimage.metrics import structural_similarity as ssim_func
from omegaconf import OmegaConf

from lib_moca.camera import MonocularCameras
from lib_mosca.dynamic_gs import DynSCFGaussian
from lib_mosca.static_gs import StaticGaussian
from lib_render.render_helper import render, GS_BACKEND


def imread_rgb(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def to_tensor(img_np):
    t = torch.from_numpy(img_np.astype(np.float32) / 127.5 - 1.0)
    return t.permute(2, 0, 1).unsqueeze(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws", type=str, required=True)
    parser.add_argument("--logdir", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    gt_dir = osp.join(args.ws, "images")
    logdir = args.logdir

    # 加载模型
    print("Loading model...")
    cams = MonocularCameras.load_from_ckpt(
        torch.load(osp.join(logdir, "photometric_cam.pth"))
    ).to(device)
    s_model = StaticGaussian.load_from_ckpt(
        torch.load(osp.join(logdir, f"photometric_s_model_{GS_BACKEND.lower()}.pth")),
        device=device,
    ).to(device)
    d_model = DynSCFGaussian.load_from_ckpt(
        torch.load(osp.join(logdir, f"photometric_d_model_{GS_BACKEND.lower()}.pth")),
        device=device,
    ).to(device)
    cams.eval(); s_model.eval(); d_model.eval()

    gt_fns = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith((".jpg", ".png"))])
    T = min(len(gt_fns), cams.T)
    print(f"GT frames: {len(gt_fns)}, Camera frames: {cams.T}, evaluating {T} frames")

    loss_fn = lpips.LPIPS(net="alex").to(device)
    psnr_list, ssim_list, lpips_list = [], [], []

    # 保存渲染帧目录
    render_dir = osp.join(logdir, "eval_train_renders")
    os.makedirs(render_dir, exist_ok=True)

    with torch.no_grad():
        for t in range(T):
            # 从训练相机视角渲染
            T_cw = cams.T_cw(t)
            gs_list = [s_model(), d_model(t)]
            render_dict = render(gs_list, cams.default_H, cams.default_W, cams.default_K, T_cw)
            pred_rgb = render_dict["rgb"].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            pred_np = (pred_rgb * 255).astype(np.uint8)

            # 读取GT
            gt_np = imread_rgb(osp.join(gt_dir, gt_fns[t]))
            if gt_np.shape[:2] != pred_np.shape[:2]:
                pred_np = cv2.resize(pred_np, (gt_np.shape[1], gt_np.shape[0]))

            # 保存渲染帧
            imageio.imwrite(osp.join(render_dir, f"{t:04d}.jpg"), pred_np)

            psnr = cv2.PSNR(gt_np, pred_np)
            s = ssim_func(gt_np, pred_np, channel_axis=2, data_range=255)
            lp = loss_fn(to_tensor(gt_np).to(device), to_tensor(pred_np).to(device)).item()

            psnr_list.append(psnr)
            ssim_list.append(s)
            lpips_list.append(lp)
            print(f"  Frame {t:03d}: PSNR={psnr:.2f}  SSIM={s:.4f}  LPIPS={lp:.4f}")

    print("\n========== 平均结果 ==========")
    print(f"  PSNR  : {np.mean(psnr_list):.4f}")
    print(f"  SSIM  : {np.mean(ssim_list):.4f}")
    print(f"  LPIPS : {np.mean(lpips_list):.4f}")

    result_path = osp.join(logdir, "eval_wild.txt")
    with open(result_path, "w") as f:
        f.write(f"PSNR: {np.mean(psnr_list):.4f}\n")
        f.write(f"SSIM: {np.mean(ssim_list):.4f}\n")
        f.write(f"LPIPS: {np.mean(lpips_list):.4f}\n")
    print(f"结果已保存到 {result_path}")

if __name__ == "__main__":
    main()
