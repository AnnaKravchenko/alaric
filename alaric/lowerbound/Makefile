# Builds liblowerbound.so, the lower-bound energy prefilter of the energy-filter action.
# alaric/lower_bound.py runs `make -C alaric/lowerbound liblowerbound.so` on first use.
#
# Target ISA: deliberately NOT -march=native, for the same reason as
# attract-jax/nb_kernel/Makefile: the .so is cached next to the sources, so on a shared
# filesystem a native build made on one node runs on every node.  ARCH follows the
# nb_kernel default; override with `make ARCH=...`.  -ffp-contract=off keeps the
# arithmetic free of FMA contraction, so results do not depend on ARCH.
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH ?= armv8-a
else
ARCH ?= haswell
endif
CFLAGS ?= -O3 -DNDEBUG -std=gnu11 -march=$(ARCH) -mtune=generic -ffp-contract=off -fPIC
ifeq ($(UNAME_S),Darwin)
LIBOMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null)
CFLAGS_INTERNAL := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
LDFLAGS ?= -shared -L$(LIBOMP_PREFIX)/lib -lomp
else
CFLAGS_INTERNAL := -fopenmp
LDFLAGS ?= -shared -fopenmp
endif

.PHONY: all clean
all: liblowerbound.so

# Link atomically: several processes on a shared filesystem may build at once, and a
# reader must never dlopen a half-written file.
liblowerbound.so: lowerbound.c Makefile
	$(CC) $(CFLAGS) $(CFLAGS_INTERNAL) lowerbound.c -o $@.tmp.$$$$ $(LDFLAGS) -lm && mv -f $@.tmp.$$$$ $@ || { rm -f $@.tmp.$$$$; exit 1; }

clean:
	rm -f liblowerbound.so liblowerbound.so.tmp.*
