CXX      := g++
VK_INC   ?= third_party/Vulkan-Headers/include
IMGUI_DIR ?= third_party/imgui
GLFW_CFLAGS ?= $(shell pkg-config --cflags glfw3 2>/dev/null)
GLFW_LIBS   ?= $(shell pkg-config --libs glfw3 2>/dev/null || echo -lglfw)
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -Iinclude -I$(VK_INC)
IMGUI_CXXFLAGS := -O3 -std=c++17 -I$(VK_INC) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends
LDFLAGS  := -lvulkan
COOPMAT2 ?= $(shell printf '\043version 450\n\043extension GL_NV_cooperative_matrix2 : require\nlayout(local_size_x=1) in;\nvoid main() {}\n' | glslangValidator --stdin -S comp -V --target-env vulkan1.3 -o /dev/null >/dev/null 2>&1 && echo 1 || echo 0)

SHADERS  := $(wildcard shaders/*.comp)
VSHADERS := $(wildcard shaders/*.vert)
FSHADERS := $(wildcard shaders/*.frag)
SPVS     := $(patsubst shaders/%.comp,build/%.spv,$(SHADERS)) \
            $(patsubst shaders/%.vert,build/%.vert.spv,$(VSHADERS)) \
            $(patsubst shaders/%.frag,build/%.frag.spv,$(FSHADERS))
SPVS += build/nedo_update_coopmat_64.spv build/nedo_update_coopmat32_64.spv
ifeq ($(COOPMAT2),1)
SPVS += build/nedo_encode_coopmat2.spv build/nedo_update_coopmat2.spv build/nedo_update_coopmat2_64.spv
endif

IMGUI_OBJS := build/imgui_imgui.o \
              build/imgui_imgui_draw.o \
              build/imgui_imgui_tables.o \
              build/imgui_imgui_widgets.o \
              build/imgui_imgui_impl_glfw.o \
              build/imgui_imgui_impl_vulkan.o

all: build/bench_vulkan build/bench_scenes_vulkan build/demo_vulkan build/test_parity_vulkan build/conformance_vulkan

build:
	mkdir -p build

build/%.spv: shaders/%.comp | build
	glslangValidator -V --target-env vulkan1.3 $< -o $@
	spirv-val --target-env vulkan1.3 $@

build/%_coopmat2.spv: shaders/%_coopmat32.comp | build
	glslangValidator -V --target-env vulkan1.3 -DCOOPMAT2=1 $< -o $@
	spirv-val --target-env vulkan1.3 $@

build/nedo_update_%_64.spv: shaders/nedo_update_%.comp | build
	glslangValidator -V --target-env vulkan1.3 -DUPDATE_VERTS=64 $< -o $@
	spirv-val --target-env vulkan1.3 $@

build/nedo_update_coopmat2_64.spv: shaders/nedo_update_coopmat32.comp | build
	glslangValidator -V --target-env vulkan1.3 -DCOOPMAT2=1 -DUPDATE_VERTS=64 $< -o $@
	spirv-val --target-env vulkan1.3 $@

build/%.vert.spv: shaders/%.vert | build
	glslangValidator -V --target-env vulkan1.3 $< -o $@
	spirv-val --target-env vulkan1.3 $@

build/%.frag.spv: shaders/%.frag | build
	glslangValidator -V --target-env vulkan1.3 $< -o $@
	spirv-val --target-env vulkan1.3 $@

build/imgui_imgui.o: $(IMGUI_DIR)/imgui.cpp | build
	$(CXX) $(IMGUI_CXXFLAGS) -c $< -o $@
build/imgui_imgui_draw.o: $(IMGUI_DIR)/imgui_draw.cpp | build
	$(CXX) $(IMGUI_CXXFLAGS) -c $< -o $@
build/imgui_imgui_tables.o: $(IMGUI_DIR)/imgui_tables.cpp | build
	$(CXX) $(IMGUI_CXXFLAGS) -c $< -o $@
build/imgui_imgui_widgets.o: $(IMGUI_DIR)/imgui_widgets.cpp | build
	$(CXX) $(IMGUI_CXXFLAGS) -c $< -o $@
build/imgui_imgui_impl_glfw.o: $(IMGUI_DIR)/backends/imgui_impl_glfw.cpp | build
	$(CXX) $(IMGUI_CXXFLAGS) $(GLFW_CFLAGS) -c $< -o $@
build/imgui_imgui_impl_vulkan.o: $(IMGUI_DIR)/backends/imgui_impl_vulkan.cpp | build
	$(CXX) $(IMGUI_CXXFLAGS) -c $< -o $@

build/bench_vulkan: $(SPVS) src/tinynedo_vulkan.cpp bench_vulkan.cpp include/tinynedo_vulkan.h include/tinynedo_app_paths.h
	$(CXX) $(CXXFLAGS) src/tinynedo_vulkan.cpp bench_vulkan.cpp -o $@ $(LDFLAGS)

build/bench_scenes_vulkan: $(SPVS) src/tinynedo_vulkan.cpp bench_scenes_vulkan.cpp include/tinynedo_vulkan.h include/tinynedo_scenes.h include/tinynedo_app_paths.h
	$(CXX) $(CXXFLAGS) src/tinynedo_vulkan.cpp bench_scenes_vulkan.cpp -o $@ $(LDFLAGS)

build/test_parity_vulkan: $(SPVS) src/tinynedo_vulkan.cpp test_parity_vulkan.cpp include/tinynedo_vulkan.h include/tinynedo_scenes.h include/tinynedo_app_paths.h
	$(CXX) $(CXXFLAGS) src/tinynedo_vulkan.cpp test_parity_vulkan.cpp -o $@ $(LDFLAGS)

build/conformance_vulkan: $(SPVS) src/tinynedo_vulkan.cpp conformance_vulkan.cpp include/tinynedo_vulkan.h include/tinynedo_app_paths.h ../../conformance/lib/tnpk.hpp
	$(CXX) $(CXXFLAGS) src/tinynedo_vulkan.cpp conformance_vulkan.cpp -o $@ $(LDFLAGS)

build/demo_vulkan: $(SPVS) $(IMGUI_OBJS) src/tinynedo_vulkan.cpp demo_vulkan.cpp include/tinynedo_vulkan.h include/tinynedo_scenes.h include/tinynedo_app_paths.h
	$(CXX) $(CXXFLAGS) $(GLFW_CFLAGS) -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends src/tinynedo_vulkan.cpp demo_vulkan.cpp $(IMGUI_OBJS) -o $@ $(LDFLAGS) $(GLFW_LIBS)

run: build/bench_vulkan
	./build/bench_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build vulkan_benchmark.json

test: build/test_parity_vulkan
	./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build
	TINYNEDO_VK_MEMORY=device ./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build -1 --storage-only

# Cross-backend conformance results (scene packs come from `node conformance/pack_scenes.mjs`).
conformance: build/conformance_vulkan
	./build/conformance_vulkan ../../conformance/out/packs ../../conformance/out/results ../../weights/tiny_nedo_v3_w32.f16.bin build

demo: build/demo_vulkan
	./build/demo_vulkan --weights ../../weights/tiny_nedo_v3_w32.f16.bin --spv build

clean:
	rm -rf build vulkan_benchmark.json

.PHONY: all run test conformance demo clean
