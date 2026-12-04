#!/bin/sh
# realsize checks (GPU shared with the live hunt; run once, 12-02-2026)
cd "$(dirname "$0")"
echo "117079 99186" | /usr/bin/time -p ./fold_prove_gpu 78 1 > realsize-prime-output_v1.0_12-02-2026.txt 2>&1
./fold_prove_gpu --x 78 64 < ../gpu-general-base/realsize-seats64_v1.1_11-29-2026.txt > x-n100k-s78_v1.0_12-02-2026.txt
head -16 ../gpu-general-base/realsize-seats64_v1.1_11-29-2026.txt | ../gpu-general-base/fold_prove_gpu --x 78 16 > x-n100k-v1.1-first16_v1.0_12-02-2026.txt
./fold_prove_gpu --x 78 64 < ../gpu-general-base/realsize-seats64-n125k_v1.1_11-29-2026.txt > x-n125k-s78_v1.0_12-02-2026.txt
head -16 ../gpu-general-base/realsize-seats64-n125k_v1.1_11-29-2026.txt | ../gpu-general-base/fold_prove_gpu --x 78 16 > x-n125k-v1.1-first16_v1.0_12-02-2026.txt
echo ALLDONE
