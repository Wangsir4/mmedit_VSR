#run in terminal:  chmod +x run_all.sh ./run_all.sh

#!/bin/bash
set -e
conda activate mmedit
cd "$(dirname "$0")"

python inference_vsr_compare.py \
    --input input_lq \
    --output output \
    --device cuda:0 \
    --save-video \
    --save-compare