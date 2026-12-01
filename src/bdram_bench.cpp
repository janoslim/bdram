/* Portable multi-threaded DRAM bandwidth benchmark (`bdram_bench`).
 *
 * Purpose:
 *   Measures sustained sequential read, non-temporal streaming write, and memory copy bandwidth
 *   using anonymous mmap buffers (so running under `bdram run` transparently tests the tiered pool
 *   against baseline Linux mmap on any Linux server).
 *
 * Usage:
 *   bdram_bench [--node N] [--threads T] [--buffer-mib 128] [--seconds 2.5] [--reps 3]
 */
#include "bdram_topology.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

using namespace bdram;

enum class SimdKind { Scalar, Avx2, Avx512 };

SimdKind detect_simd()
{
#if defined(__x86_64__)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f")) { return SimdKind::Avx512; }
  if (__builtin_cpu_supports("avx2")) { return SimdKind::Avx2; }
#endif
  return SimdKind::Scalar;
}

const char* simd_name(SimdKind k)
{
  switch (k) {
    case SimdKind::Avx512: return "avx512";
    case SimdKind::Avx2: return "avx2";
    case SimdKind::Scalar: return "scalar64";
  }
  return "scalar64";
}

#if defined(__x86_64__)
__attribute__((target("avx512f"))) std::uint64_t kernel_read_avx512(const std::uint8_t* p, std::size_t n)
{
  __m512i acc0 = _mm512_setzero_si512();
  __m512i acc1 = _mm512_setzero_si512();
  __m512i acc2 = _mm512_setzero_si512();
  __m512i acc3 = _mm512_setzero_si512();
  for (std::size_t i = 0; i + 256 <= n; i += 256) {
    acc0 = _mm512_xor_si512(acc0, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + i)));
    acc1 = _mm512_xor_si512(acc1, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + i + 64)));
    acc2 = _mm512_xor_si512(acc2, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + i + 128)));
    acc3 = _mm512_xor_si512(acc3, _mm512_load_si512(reinterpret_cast<const __m512i*>(p + i + 192)));
  }
  acc0 = _mm512_xor_si512(_mm512_xor_si512(acc0, acc1), _mm512_xor_si512(acc2, acc3));
  alignas(64) std::uint64_t lanes[8];
  _mm512_store_si512(reinterpret_cast<__m512i*>(lanes), acc0);
  return lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3] ^ lanes[4] ^ lanes[5] ^ lanes[6] ^ lanes[7];
}

__attribute__((target("avx512f"))) void kernel_write_avx512(std::uint8_t* p, std::size_t n, std::uint64_t val)
{
  __m512i const v = _mm512_set1_epi64(static_cast<long long>(val));
  for (std::size_t i = 0; i + 256 <= n; i += 256) {
    _mm512_stream_si512(reinterpret_cast<__m512i*>(p + i), v);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(p + i + 64), v);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(p + i + 128), v);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(p + i + 192), v);
  }
  _mm_sfence();
}

__attribute__((target("avx512f"))) void kernel_copy_avx512(std::uint8_t* dst, const std::uint8_t* src, std::size_t n)
{
  for (std::size_t i = 0; i + 256 <= n; i += 256) {
    __m512i const a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i));
    __m512i const a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 64));
    __m512i const a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 128));
    __m512i const a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i + 192));
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), a0);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64), a1);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128), a2);
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192), a3);
  }
  _mm_sfence();
}

__attribute__((target("avx2"))) std::uint64_t kernel_read_avx2(const std::uint8_t* p, std::size_t n)
{
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  for (std::size_t i = 0; i + 64 <= n; i += 64) {
    acc0 = _mm256_xor_si256(acc0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i)));
    acc1 = _mm256_xor_si256(acc1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 32)));
  }
  acc0 = _mm256_xor_si256(acc0, acc1);
  alignas(32) std::uint64_t lanes[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc0);
  return lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3];
}

__attribute__((target("avx2"))) void kernel_write_avx2(std::uint8_t* p, std::size_t n, std::uint64_t val)
{
  __m256i const v = _mm256_set1_epi64x(static_cast<long long>(val));
  for (std::size_t i = 0; i + 64 <= n; i += 64) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(p + i), v);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(p + i + 32), v);
  }
  _mm_sfence();
}

__attribute__((target("avx2"))) void kernel_copy_avx2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n)
{
  for (std::size_t i = 0; i + 64 <= n; i += 64) {
    __m256i const a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i const a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), a0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), a1);
  }
  _mm_sfence();
}
#endif

std::uint64_t kernel_read_scalar(const std::uint8_t* p, std::size_t n)
{
  const auto* q = reinterpret_cast<const std::uint64_t*>(p);
  std::size_t const m = n / sizeof(std::uint64_t);
  std::uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (std::size_t i = 0; i + 4 <= m; i += 4) {
    a0 ^= q[i];
    a1 ^= q[i + 1];
    a2 ^= q[i + 2];
    a3 ^= q[i + 3];
  }
  return a0 ^ a1 ^ a2 ^ a3;
}

void kernel_write_scalar(std::uint8_t* p, std::size_t n, std::uint64_t val)
{
  auto* q = reinterpret_cast<std::uint64_t*>(p);
  std::size_t const m = n / sizeof(std::uint64_t);
  for (std::size_t i = 0; i < m; ++i) { q[i] = val; }
}

void kernel_copy_scalar(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) { std::memcpy(dst, src, n); }

void pin_cpu(int cpu)
{
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)sched_setaffinity(0, sizeof set, &set);
}

enum class OpKind { Read, Write, Copy };

double run_op(OpKind op, SimdKind simd, const std::vector<int>& cpus, int threads, std::size_t buf_bytes,
              double seconds, std::uint64_t& sink_out)
{
  pthread_barrier_t start_bar;
  pthread_barrier_t end_bar;
  pthread_barrier_init(&start_bar, nullptr, static_cast<unsigned>(threads + 1));
  pthread_barrier_init(&end_bar, nullptr, static_cast<unsigned>(threads + 1));

  std::atomic<bool> stop{false};
  std::atomic<std::uint64_t> total_bytes{0};
  std::atomic<std::uint64_t> sink{0};

  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    int const cpu = cpus[static_cast<std::size_t>(t) % cpus.size()];
    workers.emplace_back([&, t, cpu] {
      pin_cpu(cpu);
      void* a_raw = mmap(nullptr, buf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (a_raw == MAP_FAILED) { std::abort(); }
      auto* a = static_cast<std::uint8_t*>(a_raw);
      std::uint8_t* b = nullptr;
      if (op == OpKind::Copy) {
        void* b_raw = mmap(nullptr, buf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (b_raw == MAP_FAILED) { std::abort(); }
        b = static_cast<std::uint8_t*>(b_raw);
      }
      // First-touch fault every page before timing.
      for (std::size_t off = 0; off < buf_bytes; off += PAGE_BYTES) {
        a[off] = static_cast<std::uint8_t>(t + 1);
        if (b != nullptr) { b[off] = 0; }
      }

      pthread_barrier_wait(&start_bar);
      std::uint64_t moved = 0;
      std::uint64_t acc = 0;
      std::uint64_t iter = 1;
      while (!stop.load(std::memory_order_relaxed)) {
        if (op == OpKind::Read) {
#if defined(__x86_64__)
          if (simd == SimdKind::Avx512) { acc ^= kernel_read_avx512(a, buf_bytes); }
          else if (simd == SimdKind::Avx2) { acc ^= kernel_read_avx2(a, buf_bytes); }
          else { acc ^= kernel_read_scalar(a, buf_bytes); }
#else
          acc ^= kernel_read_scalar(a, buf_bytes);
#endif
          moved += buf_bytes;
        } else if (op == OpKind::Write) {
          std::uint64_t const val = 0x5A5A5A5A00000000ULL | iter;
#if defined(__x86_64__)
          if (simd == SimdKind::Avx512) { kernel_write_avx512(a, buf_bytes, val); }
          else if (simd == SimdKind::Avx2) { kernel_write_avx2(a, buf_bytes, val); }
          else { kernel_write_scalar(a, buf_bytes, val); }
#else
          kernel_write_scalar(a, buf_bytes, val);
#endif
          moved += buf_bytes;
        } else {
#if defined(__x86_64__)
          if (simd == SimdKind::Avx512) { kernel_copy_avx512(b, a, buf_bytes); }
          else if (simd == SimdKind::Avx2) { kernel_copy_avx2(b, a, buf_bytes); }
          else { kernel_copy_scalar(b, a, buf_bytes); }
#else
          kernel_copy_scalar(b, a, buf_bytes);
#endif
          moved += 2ULL * buf_bytes;  // STREAM Copy convention: 1 read + 1 write per element
        }
        ++iter;
      }
      total_bytes.fetch_add(moved, std::memory_order_relaxed);
      sink.fetch_xor(acc ^ a[0] ^ (b ? b[0] : 0), std::memory_order_relaxed);
      pthread_barrier_wait(&end_bar);

      munmap(a, buf_bytes);
      if (b != nullptr) { munmap(b, buf_bytes); }
    });
  }

  pthread_barrier_wait(&start_bar);
  auto const t0 = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
  stop.store(true, std::memory_order_relaxed);
  pthread_barrier_wait(&end_bar);
  auto const t1 = std::chrono::steady_clock::now();

  for (auto& w : workers) { w.join(); }
  pthread_barrier_destroy(&start_bar);
  pthread_barrier_destroy(&end_bar);

  sink_out ^= sink.load();
  double const elapsed = std::chrono::duration<double>(t1 - t0).count();
  return static_cast<double>(total_bytes.load()) / (1e9 * elapsed);  // decimal GB/s
}

double median(std::vector<double> v)
{
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    int node = 0;
    int threads = 0;
    std::size_t buf_mib = 128;
    double seconds = 2.0;
    int reps = 3;

    for (int i = 1; i < argc; ++i) {
      std::string const arg = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) { throw std::runtime_error(arg + " requires a value"); }
        return argv[++i];
      };
      if (arg == "--node") { node = std::stoi(next()); }
      else if (arg == "--threads") { threads = std::stoi(next()); }
      else if (arg == "--buffer-mib") { buf_mib = std::stoull(next()); }
      else if (arg == "--seconds") { seconds = std::stod(next()); }
      else if (arg == "--reps") { reps = std::stoi(next()); }
      else { throw std::runtime_error("unknown option: " + arg); }
    }

    std::vector<int> cpus = list_cpus_for_node(node);
    if (cpus.empty()) {
      long const ncpu = sysconf(_SC_NPROCESSORS_ONLN);
      for (int c = 0; c < (ncpu > 0 ? static_cast<int>(ncpu) : 1); ++c) { cpus.push_back(c); }
    }
    if (threads <= 0) { threads = static_cast<int>(cpus.size()); }
    if (buf_mib < 2) { buf_mib = 2; }
    std::size_t const buf_bytes = buf_mib * MiB;
    SimdKind const simd = detect_simd();

    std::printf("bdram_bench: node=%d threads=%d per_thread_mib=%zu total_working_set_gib=%.2f simd=%s reps=%d "
                "seconds=%.1f\n",
                node, threads, buf_mib, double(threads) * double(buf_bytes) / double(GiB), simd_name(simd), reps,
                seconds);
    std::fflush(stdout);

    std::uint64_t sink = 0;
    const struct {
      const char* name;
      OpKind kind;
    } ops[] = {
        {"sequential_read", OpKind::Read},
        {"streaming_write", OpKind::Write},
        {"memory_copy", OpKind::Copy},
    };

    for (const auto& op : ops) {
      std::vector<double> vals;
      vals.reserve(static_cast<std::size_t>(reps));
      for (int r = 0; r < reps; ++r) {
        vals.push_back(run_op(op.kind, simd, cpus, threads, buf_bytes, seconds, sink));
      }
      double const med = median(vals);
      double const hi = *std::max_element(vals.begin(), vals.end());
      double const lo = *std::min_element(vals.begin(), vals.end());
      std::printf("  %-16s  median=%7.2f GB/s  (min=%6.2f, max=%6.2f)\n", op.name, med, lo, hi);
      std::fflush(stdout);
    }
    if (sink == 0xDEADBEEF12345678ULL) { std::printf("sink=%llu\n", static_cast<unsigned long long>(sink)); }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bdram_bench: %s\n", e.what());
    return 1;
  }
}
