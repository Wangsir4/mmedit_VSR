"""
inference_vsr_compare.py 批量对比推理主脚本
原生MMEditing API:
from mmedit.apis import init_model, restoration_inference
init_model(cfg, ckpt, device)：初始化模型，读取配置、加载权重
restoration_inference(model, img_list)：视频时序超分推理，输入有序LQ帧路径列表，返回dict{"output": [HWC BGR array,...]}

新增功能：
1. 批量跑5个模型
2. 保存超分帧、合成视频
3. 可选GT计算PSNR/SSIM，输出csv汇总
4. 【新增】自动生成一帧内多模型横向拼接对比图：LQ + BasicVSR + BasicVSR++ + EDVR + RealBasicVSR + RealESRGAN
"""
import argparse
import csv
import os
from pathlib import Path
from tqdm import tqdm
import cv2
import torch

from mmedit.apis import init_model, restoration_inference
from calc_metrics import compute_psnr_ssim
from utils import scan_clip_folders, frames2video

# ===================== 模型注册表，可在这里增删、修改倍率、config、权重 =====================
MODEL_LIST = [
    {
        "name": "LQ",
        "config": None,
        "checkpoint": None,
        "scale": 1
    },
    {
        "name": "BasicVSR",
        "config": "configs/restorers/basicvsr/basicvsr_reds4.py",
        "checkpoint": "weights/basicvsr_reds4.pth",
        "scale": 4
    },
    {
        "name": "BasicVSR++",
        "config": "configs/restorers/basicvsr_plusplus/basicvsr_plusplus_reds4.py",
        "checkpoint": "weights/basicvsr_plusplus_reds4.pth",
        "scale": 4
    },
    {
        "name": "EDVR",
        "config": "configs/restorers/edvr/edvr_reds4.py",
        "checkpoint": "weights/edvr_reds4.pth",
        "scale": 4
    },
    {
        "name": "RealBasicVSR",
        "config": "configs/restorers/real_basicvsr/realbasicvsr_c64b20_1x30x8_5e-5_reds4.py",
        "checkpoint": "weights/realbasicvsr_reds4.pth",
        "scale": 4
    },
    {
        "name": "RealESRGAN",
        "config": "configs/restorers/realesrgan/realesrgan_x4plus.py",
        "checkpoint": "weights/realesrgan_x4plus.pth",
        "scale": 4
    }
]

def concat_compare_image(frame_dict, save_path, font_scale=0.8):
    """
    拼接对比图：LQ + 各个模型结果横向拼在一起
    frame_dict: {model_name: bgr_img}
    """
    img_list = []
    for info in MODEL_LIST:
        m_name = info["name"]
        if m_name in frame_dict:
            img = frame_dict[m_name].copy()
            cv2.putText(img, m_name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,255,0), 2)
            img_list.append(img)
    if len(img_list) == 0:
        return
    concat_img = cv2.hconcat(img_list)
    cv2.imwrite(save_path, concat_img)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="input_lq", help="输入clip目录")
    parser.add_argument("--gt-root", type=str, default=None, help="GT高清目录，提供则计算PSNR/SSIM")
    parser.add_argument("--output", type=str, default="output")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-compare", action="store_true", help="开启拼接对比图")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    compare_dir = os.path.join(args.output, "compare_concat")
    if args.save_compare:
        os.makedirs(compare_dir, exist_ok=True)
    metric_records = []

    # 先预加载所有模型
    model_cache = {}
    for model_info in MODEL_LIST:
        m_name = model_info["name"]
        cfg_path = model_info["config"]
        ckpt_path = model_info["checkpoint"]
        if cfg_path is None:
            model_cache[m_name] = None
            continue
        print(f"Loading {m_name} ...")
        model = init_model(cfg_path, ckpt_path, device=args.device)
        model_cache[m_name] = model

    clip_list = scan_clip_folders(args.input)
    for clip_name, clip_dir in clip_list:
        lq_files = list(sorted(Path(clip_dir).glob("*.png")))
        lq_paths = [str(p) for p in lq_files]
        if len(lq_paths) == 0:
            continue
        # 保存所有模型的帧，用于拼接
        clip_frame_buff = {}
        clip_frame_buff["LQ"] = [cv2.imread(p) for p in lq_paths]

        for model_info in MODEL_LIST:
            m_name = model_info["name"]
            if m_name == "LQ":
                continue
            model = model_cache[m_name]
            scale = model_info["scale"]
            out_clip_dir = os.path.join(args.output, m_name, clip_name)
            os.makedirs(out_clip_dir, exist_ok=True)
            print(f"\nRun {m_name} | clip: {clip_name}")
            result = restoration_inference(model, lq_paths)
            pred_frames = result["output"]
            clip_frame_buff[m_name] = pred_frames

            psnr_sum = 0.0
            ssim_sum = 0.0
            count = len(pred_frames)
            for idx, frame_arr in enumerate(tqdm(pred_frames, desc=f"{clip_name}-{m_name}")):
                save_path = os.path.join(out_clip_dir, f"{idx:06d}.png")
                cv2.imwrite(save_path, frame_arr)
                # 计算指标
                if args.gt_root is not None:
                    gt_clip_dir = os.path.join(args.gt_root, clip_name)
                    gt_path = os.path.join(gt_clip_dir, f"{idx:06d}.png")
                    if os.path.exists(gt_path):
                        gt_img = cv2.imread(gt_path)
                        psnr, ssim = compute_psnr_ssim(frame_arr, gt_img)
                        psnr_sum += psnr
                        ssim_sum += ssim
            if args.gt_root is not None and count>0:
                avg_psnr = psnr_sum / count
                avg_ssim = ssim_sum / count
                metric_records.append({
                    "model": m_name,
                    "clip": clip_name,
                    "scale": scale,
                    "psnr": f"{avg_psnr:.4f}",
                    "ssim": f"{avg_ssim:.4f}"
                })
                print(f"[{m_name}] {clip_name} | PSNR:{avg_psnr:.4f}, SSIM:{avg_ssim:.4f}")
            if args.save_video:
                video_out = os.path.join(args.output, m_name, f"{clip_name}.mp4")
                frames2video(out_clip_dir, video_out)
        # 生成拼接对比图
        if args.save_compare:
            num_frame = len(lq_paths)
            for fid in range(num_frame):
                frame_dict = {}
                for m_info in MODEL_LIST:
                    mn = m_info["name"]
                    frame_dict[mn] = clip_frame_buff[mn][fid]
                concat_save = os.path.join(compare_dir, f"{clip_name}_{fid:06d}.png")
                concat_compare_image(frame_dict, concat_save)

    csv_path = os.path.join(args.output, "metrics_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["model", "clip", "scale", "psnr", "ssim"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_records)
    print(f"\n指标汇总：{csv_path}")

if __name__ == "__main__":
    main()