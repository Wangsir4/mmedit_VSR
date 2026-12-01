#run in terminal:
# 激活你的mmedit环境
# conda activate mmedit
# chmod +x download_weights_mim.sh
# bash download_weights_mim.sh


#!/bin/bash
# download_weights_mim.sh
# 采用OpenMMLab官方 mim 工具下载，避开oss防盗链403 AccessDenied
# 前置：pip install openmim，激活你的mmedit环境
set -e
CKPT_DIR="./weights"
mkdir -p ${CKPT_DIR}

echo "====================================="
echo "使用 mim 下载 MMEditing VSR 预训练权重"
echo "保存目录: ${CKPT_DIR}"
echo "====================================="

echo -e "\n[1/5] BasicVSR REDS4"
mim download mmedit --config basicvsr_reds4 --dest ${CKPT_DIR}

echo -e "\n[2/5] BasicVSR++ REDS4"
mim download mmedit --config basicvsr_plusplus_reds4 --dest ${CKPT_DIR}

echo -e "\n[3/5] EDVR REDS4"
mim download mmedit --config edvr_reds4 --dest ${CKPT_DIR}

echo -e "\n[4/5] RealBasicVSR REDS4"
mim download mmedit --config realbasicvsr_c64b20_1x30x8_5e-5_reds4 --dest ${CKPT_DIR}

echo -e "\n[5/5] RealESRGAN x4plus"
mim download mmedit --config realesrgan_x4plus --dest ${CKPT_DIR}

echo -e "\n✅ 全部下载完成！"
ls -lh ${CKPT_DIR}/