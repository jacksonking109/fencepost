#!/bin/zsh
# Builds a libFuzzer harness, arm64 only, with Homebrew llvm's clang (Apple's clang has no libFuzzer).
#   fuzz/build.sh trigger | trace_string
# Release builds are unaffected: build.sh keeps using /usr/bin/clang.
set -e
cd "${0:A:h}"
CC=/opt/homebrew/opt/llvm/bin/clang
[[ -x $CC ]] || { echo "missing $CC: brew install llvm" >&2; exit 1; }
mkdir -p out crashes
$CC -arch arm64 -isysroot "$(xcrun --show-sdk-path)" -fno-objc-arc -g -O1 \
    -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined \
    -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable \
    -o out/fuzz_$1 fuzz_$1.m -framework Metal -framework Foundation
codesign -f -s - out/fuzz_$1 2>/dev/null
echo "built fuzz/out/fuzz_$1"
