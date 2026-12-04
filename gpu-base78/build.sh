#!/bin/sh
# Build fold_prove_gpu (needs Xcode command line tools + Homebrew gmp)
cd "$(dirname "$0")" && clang -O3 -fobjc-arc -o fold_prove_gpu fold_prove_gpu.m -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp -framework Metal -framework Foundation
