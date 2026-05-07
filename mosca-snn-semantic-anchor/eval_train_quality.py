"""
在训练帧上评测重建质量 (PSNR / SSIM / LPIPS)
用法:
  python eval_train_quality.py --saved_dir <log目录> --ws <数据目录>
"""
import os, sys, argparse, glob, logging
import numpy as np
import torch
import imageio.v2 as imageio
import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib_mosca"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib_moca"))

logging.basicConfig(level=logging.INFO, format="%(message)s")

from lib_moca.camera import MonocularCameras
from lib_mosca.static_gs import StaticGaussian
from lib_mosca.dynamic_gs import DynSCFGaussian
from lib_render.render_helper import render

GS_BACKEND = os.environ.get("GS_BACKEND", "native_add3").upper().replace("-", "_")


@torch.no_grad()
def eval_train_frames(saved_dir, ws, device="cuda:0"):
    device = torch.device(device)

    # ---------- 加载模型 ----------
    logging.info("Loading models...")
    cam_ckpt = torch.load(os.path.join(saved_dir, "photometric_cam.pth"), map_location="cpu")
    cams = MonocularCameras.load_from_ckpt(cam_ckpt).to(device).eval()

    s_ckpt = torch.load(
        os.path.join(saved_dir, f"photometric_s_model_{GS_BACKEND.lower()}.pth"),
        map_location="cpu",
    )
    s_model = StaticGaussian.load_from_ckpt(s_ckpt, device=device).eval()

    d_ckpt = torch.load(
        os.path.join(saved_dir, f"photometric_d_model_{GS_BACKEND.lower()}.pth"),
        map_location="cpu",
    )
    d_model = DynSCFGaussian.load_from_ckpt(d_ckpt, device=device).eval()

    s_model.to(device)
    d_model.to(device)
    d_model.scf.to(device)

    H, W = cams.default_H, cams.default_W
    K = cams.default_K.to(device)

    # ---------- 读取输入图像 ----------
    img_dir = os.path.join(ws, "images")
    img_files = sorted(
        [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]
    )
    T = min(cams.T, len(img_files))
    logging.info(f"Evaluating {T} training frames  H={H} W={W}")

    # ---------- 计算指标 ----------
    try:
        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
        has_lpips = True
    except ImportError:
        logging.warning("lpips not installed, skipping LPIPS")
        has_lpips = False

    from skimage.metrics import structural_similarity

    psnr_list, ssim_list, lpips_list = [], [], []

    for t in tqdm(range(T)):
        # 渲染
        T_cw = cams.T_cw(t).to(device)
        render_dict = render([s_model(), d_model(t)], H, W, K, T_cw=T_cw)
        pred = render_dict["rgb"].permute(1, 2, 0).clamp(0, 1)  # [H,W,3] float

        # 读取 GT
        gt_path = os.path.join(img_dir, img_files[t])
        gt_np = imageio.imread(gt_path)
        gt_np = cv2.resize(gt_np, (int(W), int(H)))
        if gt_np.ndim == 2:
            gt_np = np.stack([gt_np] * 3, -1)
        gt_np = gt_np[:, :, :3].astype(np.float32) / 255.0

        pred_np = pred.detach().cpu().numpy().astype(np.float32)

        # PSNR
        mse = np.mean((pred_np - gt_np) ** 2)
        psnr = float("inf") if mse == 0 else 20 * np.log10(1.0 / np.sqrt(mse))
        psnr_list.append(psnr)

        # SSIM
        ssim = structural_similarity(
            gt_np, pred_np, multichannel=True, data_range=1.0, channel_axis=-1
        )
        ssim_list.append(ssim)

        # LPIPS
        if has_lpips:
            def to_tensor(x):
                return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
            lp = lpips_fn(to_tensor(gt_np), to_tensor(pred_np)).item()
            lpips_list.append(lp)

    # ---------- 汇总 ----------
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    avg_lpips = np.mean(lpips_list) if lpips_list else float("nan")

    result = (
        f"===== Train-view Quality =====\n"
        f"PSNR  : {avg_psnr:.4f} dB\n"
        f"SSIM  : {avg_ssim:.4f}\n"
        f"LPIPS : {avg_lpips:.4f}\n"
        f"Frames: {T}\n"
        f"Model : {saved_dir}\n"
    )
    print(result)

    out_path = os.path.join(saved_dir, "train_quality_metrics.txt")
    with open(out_path, "w") as f:
        f.write(result)
    logging.info(f"Saved to {out_path}")
    return avg_psnr, avg_ssim, avg_lpips


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved_dir", required=True, help="训练输出的 log 目录")
    parser.add_argument("--ws", required=True, help="数据集目录（含 images/）")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    eval_train_frames(args.saved_dir, args.ws, args.device)
