SBPL ?= ../sbplsbpl/sbpl

.PHONY: all run test test-rules test-search test-uci

all: build/slon build/slon-uci

build/slon: $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ src/slon.sbpl

build/slon-uci: $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ src/uci.sbpl

run: build/slon
	./build/slon

build/%-test: tests/%.sbpl tests/support.sbpl $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ $<

test: test-rules test-search test-uci

test-rules test-search: test-%: build/%-test
	./$<

test-uci: build/slon-uci
	python3 tests/uci.py
