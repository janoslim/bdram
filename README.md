# bdram

Linux CLI and `LD_PRELOAD` `mmap` hook for balanced DRAM channel bandwidth on systems with fragmented or asymmetric memory-channel topologies.

`bdram` reads SMBIOS (`Type 17/19/20`) and Linux `sysfs` NUMA memory blocks to inspect how physical address ranges map to memory channels, builds a multi-tier channel-interleaved page pool in `/dev/shm` ordered from widest to narrowest channel width, and intercepts large anonymous `mmap`/`mmap64` allocations (`>= 2 MiB` by default) to serve them from the highest-bandwidth tiers first before falling back to normal OS `mmap`.

## Build

Requires `gcc`/`g++` (C++17) and `make` on Linux.

```bash
make -j
make test
```

## Usage

```bash
# Inspect SMBIOS memory-channel regions and projected tiers (needs root for DMI)
./bin/bdram inspect

# Build a multi-tier pool in /dev/shm on a NUMA node (needs root for pagemap)
./bin/bdram up --node 0 --max-pool-gib 64 --reserve-free-gib 32

# Run an unmodified command with the LD_PRELOAD hook
./bin/bdram run --node 0 -- <command...>

# Check pool usage and counters
./bin/bdram status

# Run the built-in multi-threaded DRAM bandwidth benchmark
./bin/bdram bench --node 0

# Remove the pool and return memory to the OS
./bin/bdram down
```

## Environment Variables (`libbdram_mmap.so`)

- `BDRAM_POOL_PATH`: path to the `/dev/shm` pool file (expects `<path>.meta` alongside)
- `BDRAM_MIN_BYTES`: minimum anonymous `mmap` size to intercept (default: `2097152`)
- `BDRAM_START_CHUNK`: starting 2 MiB chunk index to scan from (default: `0`)
- `BDRAM_VERBOSE`: if set to `1`, prints allocation counters to `stderr` on process exit

## Notes

- Pool-backed allocations use 4 KiB pages to interleave across disjoint physical regions.
- `libbdram_mmap.so` also intercepts `munmap`, `mprotect`, `madvise(MADV_DONTNEED)`, `mremap`, and `syscall(SYS_mmap/...)` (used by runtimes like PyArrow's bundled `mimalloc`) to maintain segment alignment, lazy `PROT_NONE` zero-fill semantics, and cross-process cleanup.

## License

MIT ([LICENSE](LICENSE))
