UNAME_S := $(shell uname -s)

.PHONY: all test clean

ifeq ($(UNAME_S),Darwin)

ifeq ($(origin CC),default)
  ifneq ($(wildcard /Library/Developer/CommandLineTools/usr/bin/clang),)
    CC := /Library/Developer/CommandLineTools/usr/bin/clang
  else
    CC := cc
  endif
endif

ifneq ($(wildcard /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk),)
  SYSROOT_FLAG := -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
else
  SYSROOT_FLAG :=
endif

CFLAGS := $(SYSROOT_FLAG) -O3 -std=c11 -Wall -Wextra -Isrc
OBJC_FLAGS := -fobjc-arc
FRAMEWORKS := -framework Accelerate -framework Metal -framework Foundation

all: exp19_cfl exp19_cfl_hd128 bench_metal_64 bench_metal_128 cfl_server cfl_server_hd128 cfl_video cfl_video_hd128

exp19_cfl: src/cfl_core.c src/cfl_ckpt.c src/cfl_metal.m experiments/exp19_cfl.c src/cfl_core.h src/cfl_ckpt.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_USE_METAL -DCFL_MAX_ORGS=512 \
		src/cfl_core.c src/cfl_ckpt.c src/cfl_metal.m experiments/exp19_cfl.c \
		$(FRAMEWORKS) -lm -lpthread -o $@

exp19_cfl_hd128: src/cfl_core.c src/cfl_ckpt.c src/cfl_metal.m experiments/exp19_cfl.c src/cfl_core.h src/cfl_ckpt.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_USE_METAL -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=1024 \
		src/cfl_core.c src/cfl_ckpt.c src/cfl_metal.m experiments/exp19_cfl.c \
		$(FRAMEWORKS) -lm -lpthread -o $@

bench_metal_64: src/cfl_core.c src/cfl_metal.m experiments/bench_metal.m src/cfl_core.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_TILE_SIZE=64 -DCFL_TILE_LOG2=6 -DCFL_MAX_ORGS=1024 \
		src/cfl_core.c src/cfl_metal.m experiments/bench_metal.m \
		$(FRAMEWORKS) -lm -lpthread -o $@

bench_metal_128: src/cfl_core.c src/cfl_metal.m experiments/bench_metal.m src/cfl_core.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=1024 \
		src/cfl_core.c src/cfl_metal.m experiments/bench_metal.m \
		$(FRAMEWORKS) -lm -lpthread -o $@

cfl_server: src/cfl_core.c src/cfl_metal.m src/cfl_server.c src/cfl_core.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_USE_METAL -DCFL_MAX_ORGS=512 \
		src/cfl_core.c src/cfl_metal.m src/cfl_server.c \
		$(FRAMEWORKS) -lz -lm -lpthread -o $@

cfl_server_hd128: src/cfl_core.c src/cfl_metal.m src/cfl_server.c src/cfl_core.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_USE_METAL -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=512 \
		src/cfl_core.c src/cfl_metal.m src/cfl_server.c \
		$(FRAMEWORKS) -lz -lm -lpthread -o $@

cfl_video: src/cfl_core.c src/cfl_metal.m src/cfl_video.c src/cfl_core.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_USE_METAL -DCFL_MAX_ORGS=1024 \
		src/cfl_core.c src/cfl_metal.m src/cfl_video.c \
		$(FRAMEWORKS) -lm -lpthread -o $@

cfl_video_hd128: src/cfl_core.c src/cfl_metal.m src/cfl_video.c src/cfl_core.h src/cfl_metal.h src/sim_core.h
	$(CC) $(CFLAGS) $(OBJC_FLAGS) -DCFL_USE_METAL -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=1024 \
		src/cfl_core.c src/cfl_metal.m src/cfl_video.c \
		$(FRAMEWORKS) -lm -lpthread -o $@

else

ifeq ($(origin CC),default)
  CC := gcc
endif
NVCC ?= nvcc
# Fatbinary covering SLAC S3DF Ampere (A100 sm_80) and Ada (L40S/RTX sm_89)
NVCC_ARCH ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89
CFLAGS := -O3 -std=c11 -Wall -Wextra -fPIC -D_POSIX_C_SOURCE=200809L -DCFL_NO_ACCELERATE -Isrc
HAS_NVCC := $(shell which $(NVCC) 2>/dev/null)

ifneq ($(HAS_NVCC),)
all: exp19_cfl cfl_server cfl_cuda cfl_cuda_hd128
else
all: exp19_cfl cfl_server
endif

exp19_cfl: src/cfl_core.c src/cfl_ckpt.c experiments/exp19_cfl.c src/cfl_core.h src/cfl_ckpt.h src/sim_core.h
	$(CC) $(CFLAGS) -DCFL_MAX_ORGS=1024 \
		src/cfl_core.c src/cfl_ckpt.c experiments/exp19_cfl.c \
		-lm -lpthread -o $@

cfl_server: src/cfl_core.c src/cfl_server.c src/cfl_core.h src/sim_core.h
	$(CC) $(CFLAGS) -DCFL_MAX_ORGS=512 \
		src/cfl_core.c src/cfl_server.c \
		-lz -lm -lpthread -o $@

cfl_core.cuda.o: src/cfl_core.c src/cfl_core.h src/sim_core.h
	$(CC) $(CFLAGS) -DCFL_MAX_ORGS=1024 -c src/cfl_core.c -o $@

cfl_ckpt.cuda.o: src/cfl_ckpt.c src/cfl_ckpt.h src/cfl_core.h
	$(CC) $(CFLAGS) -DCFL_MAX_ORGS=1024 -c src/cfl_ckpt.c -o $@

cfl_cuda: src/cfl_cuda.cu src/cfl_cuda.h src/cfl_core.h src/cfl_ckpt.h cfl_core.cuda.o cfl_ckpt.cuda.o
	$(NVCC) -O3 -std=c++14 -Isrc -DCFL_NO_ACCELERATE -DCFL_MAX_ORGS=1024 $(NVCC_ARCH) \
		src/cfl_cuda.cu cfl_core.cuda.o cfl_ckpt.cuda.o -lcufft -lm -lpthread -o $@

cfl_core.hd128.o: src/cfl_core.c src/cfl_core.h src/sim_core.h
	$(CC) $(CFLAGS) -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=1024 -c src/cfl_core.c -o $@

cfl_ckpt.hd128.o: src/cfl_ckpt.c src/cfl_ckpt.h src/cfl_core.h
	$(CC) $(CFLAGS) -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=1024 -c src/cfl_ckpt.c -o $@

cfl_cuda_hd128: src/cfl_cuda.cu src/cfl_cuda.h src/cfl_core.h src/cfl_ckpt.h cfl_core.hd128.o cfl_ckpt.hd128.o
	$(NVCC) -O3 -std=c++14 -Isrc -DCFL_NO_ACCELERATE -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7 -DCFL_MAX_ORGS=1024 $(NVCC_ARCH) \
		src/cfl_cuda.cu cfl_core.hd128.o cfl_ckpt.hd128.o -lcufft -lm -lpthread -o $@

endif

test: exp19_cfl
	./exp19_cfl --mode tests
	./exp19_cfl --mode test_v3
	./exp19_cfl --mode test_c1_mitosis
	bash scripts/test_ckpt_signals.sh

clean:
	rm -rf exp19_cfl exp19_cfl_hd128 bench_metal_64 bench_metal_128 cfl_server cfl_server_hd128 cfl_video cfl_video_hd128 cfl_cuda cfl_cuda_hd128 *.o *.dSYM
