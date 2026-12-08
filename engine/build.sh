#!/bin/sh
# Build the Python DLL. Run in the MSYS2 MinGW 64-bit shell.
# Same optimisation flags as the Rack SDK, so timings carry over to the plugin.
set -e
cd "$(dirname "$0")"
mkdir -p build
g++ -std=c++11 -O3 -march=nehalem -funsafe-math-optimizations -Wall -Wextra \
    -shared -static -o build/nv_engine.dll capi.cpp
