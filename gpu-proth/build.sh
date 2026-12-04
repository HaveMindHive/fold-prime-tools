#!/bin/sh
# Build proth_gpu (needs Xcode command line tools + Homebrew gmp)
cd "$(dirname "$0")" && clang -O3 -fobjc-arc -o proth_gpu proth_gpu.m -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp -framework Metal -framework Foundation
