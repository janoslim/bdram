CC      ?= gcc
CXX     ?= g++
PREFIX  ?= /usr/local

BUILD_DIR := build
CFLAGS    := -O2 -Wall -Wextra -Werror -Iinclude
CXXFLAGS  := -O2 -std=c++17 -Wall -Wextra -Werror -Iinclude

TARGETS := $(BUILD_DIR)/bdram_pool $(BUILD_DIR)/libbdram_mmap.so $(BUILD_DIR)/bdram_bench

.PHONY: all test clean install

all: $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/bdram_pool: src/bdram_pool.cpp src/topology.cpp include/bdram_topology.hpp include/bdram_meta.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread src/bdram_pool.cpp src/topology.cpp -o $@

$(BUILD_DIR)/libbdram_mmap.so: src/bdram_mmap_hook.c include/bdram_meta.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -shared -fPIC -pthread src/bdram_mmap_hook.c -o $@.tmp.$$$$ -ldl && mv -f $@.tmp.$$$$ $@

$(BUILD_DIR)/bdram_bench: src/bdram_bench.cpp src/topology.cpp include/bdram_topology.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -pthread src/bdram_bench.cpp src/topology.cpp -o $@

$(BUILD_DIR)/test_topology: tests/test_topology.cpp src/topology.cpp include/bdram_topology.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_topology.cpp src/topology.cpp -o $@

test: all $(BUILD_DIR)/test_topology
	./tests/run_tests.sh

install: all
	install -d $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/lib/bdram
	install -m 755 $(BUILD_DIR)/bdram_pool $(DESTDIR)$(PREFIX)/lib/bdram/bdram_pool
	install -m 755 $(BUILD_DIR)/libbdram_mmap.so $(DESTDIR)$(PREFIX)/lib/bdram/libbdram_mmap.so
	install -m 755 $(BUILD_DIR)/bdram_bench $(DESTDIR)$(PREFIX)/lib/bdram/bdram_bench
	sed 's|BUILD_DIR=".*"|BUILD_DIR="$(PREFIX)/lib/bdram"|' bin/bdram > $(DESTDIR)$(PREFIX)/bin/bdram
	chmod 755 $(DESTDIR)$(PREFIX)/bin/bdram

clean:
	rm -rf $(BUILD_DIR)
