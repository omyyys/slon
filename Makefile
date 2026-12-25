SBPL ?= ../sbplsbpl/sbpl

.PHONY: all run

all: build/slon

build/slon: $(wildcard src/*.sbpl)
	mkdir -p build
	$(SBPL) -o $@ src/slon.sbpl

run: build/slon
	./build/slon
