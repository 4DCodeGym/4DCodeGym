CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC -Wall -Wno-unused-variable -Wno-sign-compare

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
ifeq ($(SDKROOT),)
DETECTED_SDK := $(shell for sdk in "$$(xcrun --show-sdk-path 2>/dev/null)" /Library/Developer/CommandLineTools/SDKs/MacOSX[0-9]*.[0-9]*.sdk /Library/Developer/CommandLineTools/SDKs/MacOSX[0-9]*.sdk /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX*.sdk; do [ -d "$$sdk" ] || continue; if printf 'int _cg_p;\n' | SDKROOT="$$sdk" $(CXX) -x c++ -std=c++17 -shared -fPIC - -o /tmp/_cg_sdk_$$$$.so >/dev/null 2>&1; then rm -f /tmp/_cg_sdk_$$$$.so; printf '%s' "$$sdk"; break; fi; rm -f /tmp/_cg_sdk_$$$$.so; done)
ifneq ($(DETECTED_SDK),)
export SDKROOT := $(DETECTED_SDK)
endif
endif
endif

TARGETS := mesh_probe.so normal_curvature.so scene_frustum_rast.so

.PHONY: all clean

all: $(TARGETS)

mesh_probe.so: mesh_probe.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

normal_curvature.so: normal_curvature.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

scene_frustum_rast.so: scene_frustum_rast.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGETS)
