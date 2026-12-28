SBPL ?= ../sbplsbpl/sbpl

.PHONY: all run test test-rules test-search

all: build/slon

build/slon: $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ src/slon.sbpl

run: build/slon
	./build/slon

build/%-test: tests/%.sbpl tests/support.sbpl $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ $<

test: test-rules test-search

test-rules test-search: test-%: build/%-test
	./$<
