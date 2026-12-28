SBPL ?= ../sbplsbpl/sbpl

.PHONY: all run test

all: build/slon

build/slon: $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ src/slon.sbpl

run: build/slon
	./build/slon

build/rules-test: tests/rules.sbpl $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ tests/rules.sbpl

test: build/rules-test
	./build/rules-test
