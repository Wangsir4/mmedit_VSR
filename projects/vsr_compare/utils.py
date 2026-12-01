# -*- coding: utf-8 -*-
"""
utils.py
通用工具函数：clip文件夹扫描、png帧序列合成mp4视频
"""
import os
import cv2
from pathlib import Path

def scan_clip_folders(root):
    """
    扫描指定根目录下一级子文件夹，每个子文件夹视为一个视频clip
    :param root: 输入根目录字符串
    :return: list，每个元素是 (clip_name, clip_full_path)，按名称升序排序
    """
    p = Path(root)
    clips = []
    # 目录不存在直接返回空列表，避免报错
    if not p.exists():
        return clips
    # 遍历一级子目录，跳过文件，只取文件夹
    for sub in sorted(p.iterdir()):
        if sub.is_dir():
            clips.append((sub.name, str(sub)))
    return clips

def frames2video(frame_dir, out_video_path, fps=24):
    """
    将一个文件夹内按名称排序的png图像序列，合成mp4视频
    :param frame_dir: 帧序列文件夹路径
    :param out_video_path: 输出mp4完整路径
    :param fps: 视频帧率，默认24fps，可根据数据集调整（REDS/Vimeo90K常用24/30）
    """
    # 读取目录下所有png，自动排序，保证时序顺序
    img_list = sorted(list(Path(frame_dir).glob("*.png")))
    # 没有图片直接退出，不生成空视频
    if len(img_list) == 0:
        return
    # 读取第一张图，获取分辨率（宽、高）
    first = cv2.imread(str(img_list[0]))
    h,w = first.shape[:2]
    # 编码格式 mp4v，兼容性好
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # 创建视频写入器
    vw = cv2.VideoWriter(out_video_path, fourcc, fps, (w,h))
    # 循环写入每一帧
    for fpath in img_list:
        im = cv2.imread(str(fpath))
        vw.write(im)
    # 释放资源，完成视频封装
    vw.release()