#run in terminal:  chmod +x download_weights.sh ./download_weights.sh

#!/bin/bash
set -e
mkdir -p weights
cd weights

echo "==== Download BasicVSR REDS4 ===="
wget -c https://download.openmmlab.com/mmediting/restorers/basicvsr/basicvsr_reds4.pth

echo "==== Download BasicVSR++ REDS4 ===="
wget -c https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_reds4.pth

echo "==== Download EDVR REDS4 ===="
wget -c https://download.openmmlab.com/mmediting/restorers/edvr/edvr_reds4.pth

echo "==== Download RealBasicVSR REDS4 ===="
wget -c https://download.openmmlab.com/mmediting/restorers/real_basicvsr/realbasicvsr_reds4.pth

echo "==== Download RealESRGAN x4plus ===="
wget -c https://download.openmmlab.com/mmediting/restorers/realesrgan/realesrgan_x4plus.pth

cd ..
echo "All weights done, dir: weights/"