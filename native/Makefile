CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -shared -fPIC -Wall -Wno-unused-variable -Wno-sign-compare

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
