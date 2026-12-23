BUILD ?= $(abspath ../../../build-hcp)
EIGEN ?= /usr/include/eigen3
.PHONY: all check demo
all:
	cmake -S ../.. -B "$(BUILD)" -DBUILD_TWO_PHASE=OFF -DCMAKE_BUILD_TYPE=Release -DEIGEN3_INCLUDE_DIR="$(EIGEN)"
	cmake --build "$(BUILD)"
check: all
	cd "$(BUILD)" && ctest --output-on-failure
demo: all
	HCP_LIBRARY="$(BUILD)/models/polycrystal/hcp.so" python3 examples/demo.py --out "$(BUILD)/results"
