#!/bin/zsh
# Builds a libFuzzer harness, arm64 only, with Homebrew llvm's clang (Apple's clang has no libFuzzer).
#   fuzz/build.sh trigger | trace_string | env | hooks | races
#   SAN=thread fuzz/build.sh hooks      TSan variant, built as out/fuzz_hooks_tsan
#   CAP=8 fuzz/build.sh races           shadow-list cap of 8 (exercises hist_trim), built as out/fuzz_races_cap8
# Release builds are unaffected: build.sh keeps using /usr/bin/clang.
set -e
cd "${0:A:h}"
CC=/opt/homebrew/opt/llvm/bin/clang
[[ -x $CC ]] || { echo "missing $CC: brew install llvm" >&2; exit 1; }
mkdir -p out crashes
if [[ $SAN == thread ]]; then
    SANFLAGS=(-fsanitize=fuzzer,thread); OUT=out/fuzz_$1_tsan
else
    SANFLAGS=(-fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined); OUT=out/fuzz_$1
fi
DEFS=()
[[ -n $CAP ]] && { DEFS=(-DFP_ENTCAP=$CAP); OUT=${OUT}_cap$CAP; }
$CC -arch arm64 -isysroot "$(xcrun --show-sdk-path)" -fno-objc-arc -g -O1 $SANFLAGS \
    -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable \
    $DEFS -o $OUT fuzz_$1.m -framework Metal -framework Foundation
codesign -f -s - $OUT 2>/dev/null
echo "built fuzz/$OUT"
