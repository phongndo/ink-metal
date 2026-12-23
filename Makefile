CXX := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -isystem third_party/metal-cpp -Isrc
LDFLAGS := -framework Foundation -framework Metal -framework QuartzCore
CPP := $(wildcard src/*.cpp src/*.hpp tests/*.cpp bench/*.cpp)
METAL := $(wildcard src/shaders/*.metal src/shaders/*.h)

fmt:
	uv run ruff format
	uv run ruff check --fix
	nixfmt flake.nix
	$(if $(CPP)$(METAL),clang-format -i $(CPP) $(METAL))

lint: lint-python lint-nix lint-cpp lint-metal
lint-python:
	uv run ruff format --check
	uv run ruff check
	uv run ty check
lint-nix:
	nixfmt --check flake.nix
	statix check flake.nix
	deadnix --fail flake.nix
lint-cpp:
	$(if $(CPP),clang-format --dry-run -Werror $(CPP))
	$(if $(filter %.cpp,$(CPP)),clang-tidy --quiet $(filter %.cpp,$(CPP)) -- $(CXXFLAGS))
lint-metal: shaders
	$(if $(METAL),clang-format --dry-run -Werror $(METAL))

.PHONY: fmt lint lint-python lint-nix lint-cpp lint-metal

# Programs. Each links the sources it uses; headers count for all of them.
GPU = src/gpu.cpp src/assets.cpp
KERNELS = src/attend.cpp src/dense.cpp src/moe.cpp $(GPU)
CORE = src/core.cpp $(KERNELS)
ENGINE = src/engine.cpp src/draft.cpp src/head.cpp $(CORE)
FRONT = src/chat.cpp src/tokenizer.cpp
build/ink: src/main.cpp src/server.cpp $(ENGINE) $(FRONT)
build/engine: bench/engine.cpp $(ENGINE) $(FRONT)
build/steps: bench/steps.cpp src/head.cpp $(CORE)
build/micro: bench/micro.cpp $(KERNELS)
build/forward2: tests/forward.cpp $(CORE)
build/passes: tests/passes.cpp $(CORE)
build/head: tests/head.cpp src/head.cpp $(GPU)
build/probe: tests/probe.cpp $(FRONT)
build/ink-fake: src/main.cpp src/server.cpp tests/fake_engine.cpp $(FRONT)
build/shader_check: tools/shader_check.cpp $(GPU)
PROGRAMS = $(addprefix build/,ink engine steps micro forward2 passes head probe ink-fake shader_check)
$(PROGRAMS): $(wildcard src/*.hpp src/shaders/*) src/head.basis
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(filter %.cpp,$^) -o $@ $(LDFLAGS)

# Compiles all shaders; needs neither weights nor a free GPU.
shaders: build/shader_check
	./build/shader_check $(wildcard src/shaders/*.metal tests/*.metal)

# Tokenizer, chat format, command line and server, without a model.
MODEL ?= $(HOME)/.cache/ink-metal/target
HF_PYTHON ?= $(HOME)/.cache/ink-metal/omlx-env/bin/python
test-front: build/probe build/ink-fake
	$(HF_PYTHON) tools/tokenizer_check.py --model $(MODEL)
	$(HF_PYTHON) tests/chat_test.py $(MODEL) build/probe
	python3 tests/server_test.py $(MODEL) build/ink-fake

.PHONY: shaders test-front

# Compares the engine's answers with those of the original weights on 36 texts, and with how far oMLX's 4-bit build is
# from them. The references are written once by: uv run python tools/research/cut_accept.py ref $(REFERENCES)
REFERENCES ?= $(HOME)/.cache/ink-metal/research/accept
accept: build/forward2
	python3 tools/guard.py --cool 80 -- ./build/forward2 $(MODEL)/model-00001-of-00001.safetensors \
		$(REFERENCES)/*.bin fast build/accept.tsv
	uv run python tools/research/accept.py build/accept.tsv

# Arithmetic, tool calls, seeds, long prompts and drafting through the real server.
test-real: build/ink
	python3 tools/guard.py --cool 60 -- python3 tests/real_test.py $(MODEL) build/ink

.PHONY: accept test-real
