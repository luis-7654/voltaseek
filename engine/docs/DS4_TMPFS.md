# Experimental GGUF expert copies across engine restarts

Off by default. This Linux x86-64 SSE4.2 experiment replaces the anonymous CPU
expert mappings with shared tmpfs mappings. It does not keep CUDA contexts,
VRAM, recoded weights, conversations or KV across starts. The GPU share and
other model tensors still load independently, before the CPU cache is checked.

## Configuration

- Use an absolute `DS4_COPY_DIR` pointing to an owner-only directory on a
  dedicated tmpfs. The directory must be mounted for the entire interval
  between processes. A Docker local tmpfs volume loses its contents when the
  last user unmounts it. Keep a separate container attached across engine
  replacements. Disable automatic restart loops during experiments.
- Set `DS4_COPY_MODE=create` once for a fresh directory, then explicitly
  select `reuse`. Creation uses exclusive files and does not replace an old
  index. A missing volume, a competing owner, a changed source or incompatible
  layout fails startup. Reuse never falls back to a complete cold CPU copy.
- `DS4_COPY_REFILL_MB` limits requested CPU payload on reuse in decimal MB
  (0 by default, maximum 262144). Zero permits only complete hits. Swaps and
  changed placement normally cause some misses. The limit excludes filesystem
  read-ahead, GPU loading and other reads. It is not a host I/O throttle.
- Use `--mmap-experts off`, `DS4_COPY_HUGETLB=0`, full copies, no RAM tier,
  store, copy cap or `DS4_COPY_SWAP`. Normal CPU/VRAM swaps are supported.
  Keep GGUF files read-only, unchanged and trusted. Index identity uses file
  metadata and byte ranges. Increment the format version for incompatible
  changes. CRC32C detects accidental errors, it provides no authentication.
- Budget for all parts including spare slots, file rounding, previous per-layer
  high-water marks, and later allocations such as the recode cache. The check
  uses remaining tmpfs space and available memory minus the RAM margin. It
  does not reserve pages. A concurrent allocator can still cause OOM or SIGBUS.
  Verify NUMA placement and shmem huge page policy separately.

Each layer owns a file per NUMA part and an index. The engine invalidates the
slot before writing either part and publishes the expert ID and checksum in a
single aligned atomic store afterwards. At startup it checks the saved slots,
claims hits by ID, assigns misses to unused slots and leaves a spare if needed.
A full verification reads the arena from RAM. Never change files under a live
mapping. Before returning to anonymous allocations release all holders of the
temporary volume and confirm the memory is free. Two arenas may not fit.

## Isolated test

The CTest target is `ds4_tmpfs_test`. To exercise two different engine-like
containers on one tmpfs, use an existing Linux image with Bash, g++, tar and
the UBSan runtime. From the repository root run

```bash
tar -cf - src/ds4/ds4_{copy_cache,cache_swap}.hpp tests/ds4_{tmpfs,cache_swap}_test.cpp |
  TEST_IMAGE=my-local-build-image bash tests/ds4_tmpfs_docker.sh
```

This creates a temporary 16 MiB Docker volume and removes it after the test.
It exercises synthetic parts, interrupted writes, swaps, metadata and checksum
failures. Real GPU transfers, production NUMA placement and throughput require
separate end-to-end validation.

## Guarded first fill on dl380

The opt-in `DS4_LOAD_PERMIT` points at an atomically renewed two-integer file
on shared tmpfs. The fields are Linux monotonic milliseconds and a rate in
decimal MB/s. A missing, zero, invalid, future or stale (3 s) lease stops new
expert reads, with a five-minute timeout. Two GPU readers and the configured
CPU copy readers share a paced queue. A permit covers one expert. In-flight
I/O, kernel readahead and nonexpert reads are outside this bound. This is a
feedback controller, not an assurance of host availability.

The stack-specific watcher checks DNS, HTTP, PSI, disk wait and available
memory twice a second. It has no exposed listener or Docker socket. It also
holds the RAM mount. The disk names, service addresses and thresholds in
`docker/ds4/watcher.py` are site-specific. Verify them before reuse. Cold
creation uses 118 GiB of **capacity**, demand allocated, without shmem THP.
The original anonymous loader requested THP. Compare CPU performance before
drawing conclusions. With a warm cache, stopping the watcher and engine
together loses the contents. Never restart an engine configured for create
against an existing cache. Select reuse and size the CPU refill limit based on
actual misses. Keep the health probe and admission fence separate.
