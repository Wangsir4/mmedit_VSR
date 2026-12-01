# -*- coding: utf-8 -*-
"""
calc_metrics.py
功能：计算VSR任务的PSNR、SSIM指标
约定：遵循视频超分通用评估方案：在Y通道（亮度通道）计算指标，而不是RGB/BGR三通道
输入图像格式：opencv读取的BGR、uint8、HWC数组

原项目中的测评指标都有:
（PSNR、SSIM、NIQE、PI 等，REDS/Vimeo90K 上的官方结果）


"""
import cv2
import numpy as np

def compute_psnr_ssim(img_pred, img_gt):
    """
    计算单张超分图和真值图之间的PSNR、SSIM
    :param img_pred: 模型输出超分图像，BGR uint8 HWC
    :param img_gt: 高清真值GT图像，BGR uint8 HWC
    :return: psnr(float), ssim(float)
    PSNR：峰值信噪比，越高越好；反映像素级误差
    SSIM：结构相似性，越高越好；反映图像结构、纹理相似度，更贴近人眼主观感受
    """
    # 转为float32，避免uint8溢出、截断
    img_pred = img_pred.astype(np.float32)
    img_gt = img_gt.astype(np.float32)

    # ===================== PSNR计算 =====================
    # MSE：均方误差
    mse = np.mean((img_pred - img_gt) ** 2)
    # MSE=0代表两张图完全一致，PSNR无穷大，这里设置上限100
    if mse == 0:
        psnr = 100.0
    else:
        # PSNR公式：PSNR = 10*log10(MAX^2 / MSE)，图像MAX=255
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))

    # ===================== SSIM计算 =====================
    def ssim_single_channel(x, y):
        """
        单通道SSIM实现，经典Wang Z. SSIM公式
        C1、C2是稳定常数，防止分母为0，标准取值：(0.01*255)^2、(0.03*255)^2
        使用高斯窗口滤波，和VSR论文评估惯例保持一致
        """
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        # 高斯模糊求均值 mu_x, mu_y
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        # 方差、协方差
        sigma_x2 = cv2.GaussianBlur(x*x, (11,11),1.5) - mu_x*mu_x
        sigma_y2 = cv2.GaussianBlur(y*y, (11,11),1.5) - mu_y*mu_y
        sigma_xy = cv2.GaussianBlur(x*y, (11,11),1.5) - mu_x*mu_y
        # SSIM map逐像素计算
        ssim_map = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x2 + sigma_y2 + C2))
        # 返回整张图SSIM均值
        return np.mean(ssim_map)

    # 转灰度图（等价于Y通道简化，VSR主流评估方式）
    gray_p = cv2.cvtColor(img_pred, cv2.COLOR_BGR2GRAY)
    gray_g = cv2.cvtColor(img_gt, cv2.COLOR_BGR2GRAY)
    ssim_val = ssim_single_channel(gray_p, gray_g)

    return float(psnr), float(ssim_val)