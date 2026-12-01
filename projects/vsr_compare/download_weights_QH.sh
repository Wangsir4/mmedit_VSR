#run in terminal bash:  
    # chmod +x download_weights_QH.sh 
    # dos2unix download_weights_QH.sh
    # ./download_weights_QH.sh 或者 download_weights_QH.sh

#!/bin/bash
# download_weights.sh
# 功能：批量下载VSR预训练权重（BasicVSR, BasicVSR++, EDVR, RealBasicVSR）
# 镜像源：清华OpenMMLab国内镜像，解决国外源超时、404问题
# 前置依赖：wget


set -e
# 权重保存目录
CKPT_DIR="./weights"     #from checkpoints dir changed to weights dir.
mkdir -p ${CKPT_DIR}

echo "====================================="
echo "开始下载 VSR 预训练权重（清华镜像源）"
echo "保存目录: ${CKPT_DIR}"
echo "====================================="

# wget参数说明
# -c 断点续传；--tries=10 重试10次；--timeout=30 超时30s
WGET_OPTS="-c --tries=10 --timeout=30"

# -------------------------- BasicVSR (REDS4) --------------------------
echo -e "\n[1/4] 下载 BasicVSR REDS4"
wget ${WGET_OPTS} \
https://openmmlab.oss-cn-beijing.aliyuncs.com/mmediting/restorers/basicvsr/basicvsr_reds4_20210405-2908997f.pth \
-O ${CKPT_DIR}/basicvsr_reds4.pth

# -------------------------- BasicVSR++ (REDS4) --------------------------
echo -e "\n[2/4] 下载 BasicVSR++ REDS4"
wget ${WGET_OPTS} \
https://openmmlab.oss-cn-beijing.aliyuncs.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_reds4_20210808-7820955f.pth \
-O ${CKPT_DIR}/basicvsr_plusplus_reds4.pth

# -------------------------- EDVR (REDS4) --------------------------
echo -e "\n[3/4] 下载 EDVR REDS4"
wget ${WGET_OPTS} \
https://openmmlab.oss-cn-beijing.aliyuncs.com/mmediting/restorers/edvr/edvr_reds4_20210405-47f1243b.pth \
-O ${CKPT_DIR}/edvr_reds4.pth

# -------------------------- RealBasicVSR (REDS4) --------------------------
echo -e "\n[4/4] 下载 RealBasicVSR REDS4"
wget ${WGET_OPTS} \
https://openmmlab.oss-cn-beijing.aliyuncs.com/mmediting/restorers/real_basicvsr/realbasicvsr_c64b20_1x30x8_5e-5_reds4_20220413-3039aa2b.pth \
-O ${CKPT_DIR}/realbasicvsr_reds4.pth

# -------------------------- Real-ESRGAN x4plus 额外补充 --------------------------
echo -e "\n[额外] 下载 RealESRGAN x4plus"
wget ${WGET_OPTS} \
https://openmmlab.oss-cn-beijing.aliyuncs.com/mmediting/restorers/realesrgan/realesrgan_x4plus.pth \
-O ${CKPT_DIR}/realesrgan_x4plus.pth

echo -e "\n====================================="
echo "✅ 全部权重下载完成！"
echo "权重文件存放路径：${CKPT_DIR}/"
ls -lh ${CKPT_DIR}/
echo "====================================="