#OpenXLab 国内镜像，解决官网 Vimeo90K 403 Forbidden 问题
#REDS 包含 train/val/test，和 MMEditing SRREDSDataset 直接适配
#下载后在执行时，需要把数据集里 LQ 帧 clip 目录软链接到 input_lq 做评估
#run in terminal:  chmod +x download_datasets.sh ./download_datasets.sh

#!/bin/bash
set -e
mkdir -p datasets
cd datasets

echo "==== Vimeo90K (OpenDataLab/Vimeo90K) ===="
openxlab dataset get --dataset-repo OpenDataLab/Vimeo90K

echo "==== REDS 数据集 ===="
openxlab dataset get --dataset-repo OpenDataLab/REDS

cd ..
echo "数据集下载完成，存放目录 datasets/"