# flairhubcl: convenience wrapper around the CMake build in ./build.
# SPDX-License-Identifier: Unlicense

BUILD  ?= build
PREFIX ?= $(HOME)/.local
# The Python module goes to the user site of PREFIX=~/.local.
PYDIR  ?= $(shell python3 -c 'import site; print(site.getusersitepackages())')

.PHONY: all test install clean

all:
	cmake -S . -B $(BUILD) -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_INSTALL_PREFIX=$(PREFIX) -DFLAIRHUBCL_PYTHON_DIR=$(PYDIR)
	cmake --build $(BUILD) -j

test: all
	BUILD=$(BUILD) ./tests/run_tests.sh

install: all
	cmake --install $(BUILD)

clean:
	rm -rf $(BUILD)
