// coverage: which seats of a seat file have a verdict in the result files, and do any verdicts disagree.
// usage: coverage seats_file result_file [result_file ...]
//   seats_file: "k n" lines. result files: "k n PRIME|composite|undecided seconds" lines (other lines are skipped).
//   prints: seats, seats with a verdict, seats without one at or below the highest tested n, disagreements, PRIME seats.
// build: cc -O3 -o coverage coverage.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define BITS 22
#define SIZE (1u << BITS)
static uint64_t key[SIZE]; static uint8_t val[SIZE];   // val: 0 empty, 1 seat, bit 2 composite, bit 4 PRIME, bit 8 undecided

static uint32_t slot(uint64_t kk) {
    uint32_t h = (uint32_t)((kk * 0x9E3779B97F4A7C15ull) >> (64 - BITS));
    while (val[h] && key[h] != kk) h = (h + 1) & (SIZE - 1);
    return h;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s seats_file result_file...\n", argv[0]); return 2; }
    unsigned long k, n, seats = 0, maxn = 0; char line[512], v[32];
    FILE *f = fopen(argv[1], "r"); if (!f) { perror(argv[1]); return 2; }
    while (fgets(line, sizeof line, f)) if (sscanf(line, "%lu %lu", &k, &n) == 2) {
        uint64_t kk = ((uint64_t)k << 20) | n; uint32_t h = slot(kk);
        if (!val[h]) { key[h] = kk; val[h] = 1; seats++; }
    }
    fclose(f);
    for (int i = 2; i < argc; i++) {
        if (!(f = fopen(argv[i], "r"))) { perror(argv[i]); return 2; }
        while (fgets(line, sizeof line, f)) if (sscanf(line, "%lu %lu %31s", &k, &n, v) == 3) {
            int bit = !strcmp(v, "composite") ? 2 : !strcmp(v, "PRIME") ? 4 : !strcmp(v, "undecided") ? 8 : 0;
            if (!bit) continue;
            uint32_t h = slot(((uint64_t)k << 20) | n);
            if (!val[h]) continue;                        // verdict for a seat not in this seat file
            val[h] |= bit; if (n > maxn) maxn = n;
        }
        fclose(f);
    }
    unsigned long done = 0, gap = 0, conflict = 0, und = 0;
    for (uint32_t h = 0; h < SIZE; h++) if (val[h]) {
        int vb = val[h] & 14; n = key[h] & 0xFFFFF; k = key[h] >> 20;
        if (vb) done++; else if (n <= maxn) { gap++; printf("no verdict: %lu %lu\n", k, n); }
        if ((vb & 2) && (vb & 4)) { conflict++; printf("DISAGREE: %lu %lu\n", k, n); }
        if (vb & 8) und++;
        if (vb & 4) printf("PRIME: %lu %lu\n", k, n);
    }
    printf("seats %lu, with verdict %lu, without verdict at n <= %lu: %lu, disagreements %lu, undecided %lu\n",
           seats, done, maxn, gap, conflict, und);
    return conflict ? 1 : 0;
}
