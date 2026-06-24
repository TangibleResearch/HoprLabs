CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra

.PHONY: all clean

all: matmul

matmul: matmul.c matmul.h
	$(CC) $(CFLAGS) matmul.c -o matmul

clean:
	rm -f matmul
