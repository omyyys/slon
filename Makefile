NARA ?= ../nara/nara

.PHONY: all run bench test test-rules test-search test-uci test-bench

all: build/slon build/slon-uci

build/slon: $(wildcard src/*.nara)
	mkdir -p build
	$(NARA) -o $@ src/slon.nara

build/slon-uci: $(wildcard src/*.nara)
	mkdir -p build
	$(NARA) -o $@ src/uci.nara

run: build/slon
	./build/slon

build/%-test: tests/%.nara tests/support.nara $(wildcard src/*.nara)
	mkdir -p build
	$(NARA) -o $@ $<

bench: build/slon-uci
	python3 bench/bench.py $<

build/search-test: tests/exchange.nara

test: test-rules test-search test-uci test-bench

test-rules test-search: test-%: build/%-test
	./$<

test-uci: build/slon-uci
	python3 tests/uci.py

test-bench: build/slon-uci
	python3 bench/test_bench.py
