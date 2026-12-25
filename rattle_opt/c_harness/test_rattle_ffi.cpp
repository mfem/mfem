// SPDX-License-Identifier: BSD-3-Clause
// Direct C++ FFI parity & pinned CPU-0 benchmark harness for libmfem_rattle.so

#include "mfem_rattle.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr size_t kDofE = 64;
constexpr size_t kSymmDim = 6;
constexpr int kWarmupRounds = 5;

template <typename T>
std::vector<T> load_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "ERROR: failed to open %s\n", path.c_str());
    std::exit(1);
  }
  const size_t sz = static_cast<size_t>(f.tellg());
  if (sz % sizeof(T) != 0) {
    std::fprintf(stderr, "ERROR: unaligned byte size %zu in %s\n", sz, path.c_str());
    std::exit(1);
  }
  f.seekg(0);
  std::vector<T> v(sz / sizeof(T));
  if (!f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz))) {
    std::fprintf(stderr, "ERROR: failed to read %s\n", path.c_str());
    std::exit(1);
  }
  return v;
}

uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t ulp_diff_f64(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return 0;
  if (std::isnan(a) || std::isnan(b)) return ~0ULL;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  if ((ua & 0x7FFFFFFFFFFFFFFFULL) == 0 && (ub & 0x7FFFFFFFFFFFFFFFULL) == 0) {
    return (ua == ub) ? 0ULL : 1ULL;
  }
  auto to_ordered = [](uint64_t u) -> __int128 {
    constexpr uint64_t sign = 0x8000000000000000ULL;
    return (u & sign) ? -static_cast<__int128>(u & ~sign)
                      : static_cast<__int128>(u);
  };
  const __int128 d = to_ordered(ua) - to_ordered(ub);
  return static_cast<uint64_t>(d < 0 ? -d : d);
}

struct DiffStats {
  double max_abs = 0.0;
  double max_rel = 0.0;
  uint64_t max_ulp = 0;
};

DiffStats compare_vecs(const std::vector<double>& a, const std::vector<double>& b) {
  DiffStats s;
  if (a.size() != b.size()) {
    s.max_abs = std::numeric_limits<double>::infinity();
    s.max_rel = std::numeric_limits<double>::infinity();
    s.max_ulp = ~0ULL;
    return s;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    const double denom = std::max({1.0, std::abs(a[i]), std::abs(b[i])});
    s.max_abs = std::max(s.max_abs, d);
    s.max_rel = std::max(s.max_rel, d / denom);
    s.max_ulp = std::max(s.max_ulp, ulp_diff_f64(a[i], b[i]));
  }
  return s;
}

template <typename T>
inline void do_not_optimize(T const& val) {
  asm volatile("" : : "r,m"(val) : "memory");
}

inline void clobber_memory() {
  asm volatile("" : : : "memory");
}

template <typename Fn>
double bench_median_ns(Fn&& fn, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) {
    fn();
    clobber_memory();
  }
  std::vector<double> t;
  t.reserve(static_cast<size_t>(rounds));
  for (int r = 0; r < rounds; ++r) {
    clobber_memory();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    clobber_memory();
    t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

template <typename Setup, typename Fn>
double bench_median_ns_with_setup(Setup&& setup, Fn&& fn, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) {
    setup();
    fn();
    clobber_memory();
  }
  std::vector<double> t;
  t.reserve(static_cast<size_t>(rounds));
  for (int r = 0; r < rounds; ++r) {
    setup();
    clobber_memory();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    clobber_memory();
    t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  std::string oracle_dir = "oracle";
  int rounds = 25;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
      oracle_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      rounds = std::max(1, std::atoi(argv[++i]));
    }
  }

  const auto mass_B = load_bin<double>(oracle_dir + "/in_mass_B.bin");
  const auto mass_D = load_bin<double>(oracle_dir + "/in_mass_D.bin");
  const auto mass_X = load_bin<double>(oracle_dir + "/in_mass_X.bin");
  const auto mass_Y0 = load_bin<double>(oracle_dir + "/in_mass_Y0.bin");
  const auto ref_mass_Y = load_bin<double>(oracle_dir + "/ref_mass_Y.bin");

  const auto diff_B = load_bin<double>(oracle_dir + "/in_diff_B.bin");
  const auto diff_G = load_bin<double>(oracle_dir + "/in_diff_G.bin");
  const auto diff_D = load_bin<double>(oracle_dir + "/in_diff_D.bin");
  const auto diff_X = load_bin<double>(oracle_dir + "/in_diff_X.bin");
  const auto diff_Y0 = load_bin<double>(oracle_dir + "/in_diff_Y0.bin");
  const auto ref_diff_Y = load_bin<double>(oracle_dir + "/ref_diff_Y.bin");

  const auto vec_alpha_v = load_bin<double>(oracle_dir + "/in_vec_alpha.bin");
  const auto vec_x = load_bin<double>(oracle_dir + "/in_vec_x.bin");
  const auto vec_y0 = load_bin<double>(oracle_dir + "/in_vec_y0.bin");
  const auto ref_vec_axpy = load_bin<double>(oracle_dir + "/ref_vec_axpy.bin");
  const auto ref_vec_dot_v = load_bin<double>(oracle_dir + "/ref_vec_dot.bin");

  if (mass_B.size() < 16 || diff_B.size() < 16 || diff_G.size() < 16 ||
      mass_X.size() % kDofE != 0 || diff_X.size() % kDofE != 0 ||
      mass_D.size() != mass_X.size() || mass_Y0.size() != mass_X.size() ||
      ref_mass_Y.size() != mass_X.size() ||
      diff_D.size() != diff_X.size() * kSymmDim || diff_Y0.size() != diff_X.size() ||
      ref_diff_Y.size() != diff_X.size() ||
      vec_alpha_v.size() != 1 || ref_vec_dot_v.size() != 1 ||
      vec_x.size() != vec_y0.size() || ref_vec_axpy.size() != vec_x.size()) {
    std::fprintf(stderr, "ERROR: unexpected MFEM oracle fixture dimensions\n");
    return 1;
  }

  const size_t ne_mass = mass_X.size() / kDofE;
  const size_t ne_diff = diff_X.size() / kDofE;
  const size_t vec_n = vec_x.size();
  const double alpha = vec_alpha_v[0];
  const double ref_dot = ref_vec_dot_v[0];

  int fails = 0;
  auto check = [&](const char* name, bool ok) {
    std::printf("PARITY %-34s : %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
  };

  // Track 1: PA Mass 3D Q4
  std::vector<double> mass_base = mass_Y0, mass_opt = mass_Y0;
  mfem_rattle_pa_mass_3d_q4_base(mass_B.data(), mass_B.size(),
                                 mass_D.data(), mass_D.size(),
                                 mass_X.data(), mass_X.size(),
                                 mass_base.data(), mass_base.size(), ne_mass);
  mfem_rattle_pa_mass_3d_q4_opt(mass_B.data(), mass_B.size(),
                                mass_D.data(), mass_D.size(),
                                mass_X.data(), mass_X.size(),
                                mass_opt.data(), mass_opt.size(), ne_mass);
  const DiffStats m_bo = compare_vecs(mass_base, mass_opt);
  const DiffStats m_br = compare_vecs(mass_base, ref_mass_Y);
  const DiffStats m_or = compare_vecs(mass_opt, ref_mass_Y);
  std::printf("  pa_mass   base vs opt : max_rel=%.3e max_ulp=%llu\n",
              m_bo.max_rel, static_cast<unsigned long long>(m_bo.max_ulp));
  std::printf("  pa_mass   opt  vs ref : max_rel=%.3e max_ulp=%llu fnv=%016llx\n",
              m_or.max_rel, static_cast<unsigned long long>(m_or.max_ulp),
              static_cast<unsigned long long>(fnv1a_bytes(mass_opt.data(), mass_opt.size() * 8)));
  check("pa_mass_3d_q4 base vs ref", m_br.max_rel <= 1e-13);
  check("pa_mass_3d_q4 opt  vs ref", m_or.max_rel <= 1e-13);
  check("pa_mass_3d_q4 base vs opt", m_bo.max_rel <= 1e-13);

  // Track 2: PA Diffusion 3D Q4
  std::vector<double> diff_base = diff_Y0, diff_opt = diff_Y0;
  mfem_rattle_pa_diffusion_3d_q4_base(diff_B.data(), diff_B.size(),
                                      diff_G.data(), diff_G.size(),
                                      diff_D.data(), diff_D.size(),
                                      diff_X.data(), diff_X.size(),
                                      diff_base.data(), diff_base.size(), ne_diff);
  mfem_rattle_pa_diffusion_3d_q4_opt(diff_B.data(), diff_B.size(),
                                     diff_G.data(), diff_G.size(),
                                     diff_D.data(), diff_D.size(),
                                     diff_X.data(), diff_X.size(),
                                     diff_opt.data(), diff_opt.size(), ne_diff);
  const DiffStats d_bo = compare_vecs(diff_base, diff_opt);
  const DiffStats d_br = compare_vecs(diff_base, ref_diff_Y);
  const DiffStats d_or = compare_vecs(diff_opt, ref_diff_Y);
  std::printf("  pa_diff   base vs opt : max_rel=%.3e max_ulp=%llu\n",
              d_bo.max_rel, static_cast<unsigned long long>(d_bo.max_ulp));
  std::printf("  pa_diff   opt  vs ref : max_rel=%.3e max_ulp=%llu fnv=%016llx\n",
              d_or.max_rel, static_cast<unsigned long long>(d_or.max_ulp),
              static_cast<unsigned long long>(fnv1a_bytes(diff_opt.data(), diff_opt.size() * 8)));
  check("pa_diffusion_3d_q4 base vs ref", d_br.max_rel <= 1e-13);
  check("pa_diffusion_3d_q4 opt  vs ref", d_or.max_rel <= 1e-13);
  check("pa_diffusion_3d_q4 base vs opt", d_bo.max_rel <= 1e-13);

  // Track 3: Vector axpy & dot
  std::vector<double> axpy_base = vec_y0, axpy_opt = vec_y0;
  mfem_rattle_vec_axpy_f64_base(alpha, vec_x.data(), vec_n, axpy_base.data(), vec_n);
  mfem_rattle_vec_axpy_f64_opt(alpha, vec_x.data(), vec_n, axpy_opt.data(), vec_n);
  const DiffStats a_bo = compare_vecs(axpy_base, axpy_opt);
  const DiffStats a_br = compare_vecs(axpy_base, ref_vec_axpy);
  const DiffStats a_or = compare_vecs(axpy_opt, ref_vec_axpy);
  std::printf("  vec_axpy  opt  vs ref : max_rel=%.3e max_ulp=%llu fnv=%016llx\n",
              a_or.max_rel, static_cast<unsigned long long>(a_or.max_ulp),
              static_cast<unsigned long long>(fnv1a_bytes(axpy_opt.data(), axpy_opt.size() * 8)));
  check("vec_axpy_f64 base vs opt", a_bo.max_ulp == 0);
  check("vec_axpy_f64 base vs ref", a_br.max_ulp <= 1);
  check("vec_axpy_f64 opt  vs ref", a_or.max_ulp <= 1);

  const double dot_base = mfem_rattle_vec_dot_f64_base(vec_x.data(), vec_n, vec_y0.data(), vec_n);
  const double dot_opt = mfem_rattle_vec_dot_f64_opt(vec_x.data(), vec_n, vec_y0.data(), vec_n);
  const double dot_denom = std::max({1.0, std::abs(ref_dot)});
  const double dot_rel_b = std::abs(dot_base - ref_dot) / dot_denom;
  const double dot_rel_o = std::abs(dot_opt - ref_dot) / dot_denom;
  const double dot_rel_bo = std::abs(dot_base - dot_opt) / dot_denom;
  std::printf("  vec_dot   base=%.15g opt=%.15g ref=%.15g (rel_o=%.3e)\n",
              dot_base, dot_opt, ref_dot, dot_rel_o);
  check("vec_dot_f64 base vs ref", dot_rel_b <= 1e-12);
  check("vec_dot_f64 opt  vs ref", dot_rel_o <= 1e-12);
  check("vec_dot_f64 base vs opt", dot_rel_bo <= 1e-12);

  if (fails != 0) {
    std::fprintf(stderr, "FAILED %d parity checks!\n", fails);
    return 1;
  }

  // Pinned CPU-0 benchmarks (run via: taskset -c 0 ./test_rattle_ffi)
  std::printf("\n=== Rattle FFI Pinned Benchmarks (libmfem_rattle.so, rounds=%d) ===\n", rounds);
  auto report = [](const char* name, double ns_b, double ns_o, size_t units, const char* unit_lbl) {
    std::printf("  %-26s : base=%8.2f us (%7.2f ns/%s)  opt=%8.2f us (%7.2f ns/%s)  speedup=%5.2fx\n",
                name, ns_b / 1e3, ns_b / static_cast<double>(units), unit_lbl,
                ns_o / 1e3, ns_o / static_cast<double>(units), unit_lbl,
                ns_b / ns_o);
  };

  report("pa_mass_3d_q4 (pure)",
         bench_median_ns_with_setup(
             [&]() { std::memcpy(mass_base.data(), mass_Y0.data(), mass_Y0.size() * sizeof(double)); },
             [&]() {
               mfem_rattle_pa_mass_3d_q4_base(mass_B.data(), mass_B.size(),
                                              mass_D.data(), mass_D.size(),
                                              mass_X.data(), mass_X.size(),
                                              mass_base.data(), mass_base.size(), ne_mass);
               do_not_optimize(mass_base[0]);
             },
             kWarmupRounds, rounds),
         bench_median_ns_with_setup(
             [&]() { std::memcpy(mass_opt.data(), mass_Y0.data(), mass_Y0.size() * sizeof(double)); },
             [&]() {
               mfem_rattle_pa_mass_3d_q4_opt(mass_B.data(), mass_B.size(),
                                             mass_D.data(), mass_D.size(),
                                             mass_X.data(), mass_X.size(),
                                             mass_opt.data(), mass_opt.size(), ne_mass);
               do_not_optimize(mass_opt[0]);
             },
             kWarmupRounds, rounds),
         ne_mass, "el");

  report("pa_diffusion_3d_q4 (pure)",
         bench_median_ns_with_setup(
             [&]() { std::memcpy(diff_base.data(), diff_Y0.data(), diff_Y0.size() * sizeof(double)); },
             [&]() {
               mfem_rattle_pa_diffusion_3d_q4_base(diff_B.data(), diff_B.size(),
                                                   diff_G.data(), diff_G.size(),
                                                   diff_D.data(), diff_D.size(),
                                                   diff_X.data(), diff_X.size(),
                                                   diff_base.data(), diff_base.size(), ne_diff);
               do_not_optimize(diff_base[0]);
             },
             kWarmupRounds, rounds),
         bench_median_ns_with_setup(
             [&]() { std::memcpy(diff_opt.data(), diff_Y0.data(), diff_Y0.size() * sizeof(double)); },
             [&]() {
               mfem_rattle_pa_diffusion_3d_q4_opt(diff_B.data(), diff_B.size(),
                                                  diff_G.data(), diff_G.size(),
                                                  diff_D.data(), diff_D.size(),
                                                  diff_X.data(), diff_X.size(),
                                                  diff_opt.data(), diff_opt.size(), ne_diff);
               do_not_optimize(diff_opt[0]);
             },
             kWarmupRounds, rounds),
         ne_diff, "el");

  report("vec_axpy_f64",
         bench_median_ns_with_setup(
             [&]() { std::memcpy(axpy_base.data(), vec_y0.data(), vec_n * sizeof(double)); },
             [&]() {
               mfem_rattle_vec_axpy_f64_base(alpha, vec_x.data(), vec_n, axpy_base.data(), vec_n);
               do_not_optimize(axpy_base[0]);
             },
             kWarmupRounds, rounds),
         bench_median_ns_with_setup(
             [&]() { std::memcpy(axpy_opt.data(), vec_y0.data(), vec_n * sizeof(double)); },
             [&]() {
               mfem_rattle_vec_axpy_f64_opt(alpha, vec_x.data(), vec_n, axpy_opt.data(), vec_n);
               do_not_optimize(axpy_opt[0]);
             },
             kWarmupRounds, rounds),
         vec_n, "e");

  volatile double dot_sink = 0.0;
  report("vec_dot_f64",
         bench_median_ns(
             [&]() { dot_sink = mfem_rattle_vec_dot_f64_base(vec_x.data(), vec_n, vec_y0.data(), vec_n); },
             kWarmupRounds, rounds),
         bench_median_ns(
             [&]() { dot_sink = mfem_rattle_vec_dot_f64_opt(vec_x.data(), vec_n, vec_y0.data(), vec_n); },
             kWarmupRounds, rounds),
         vec_n, "e");
  (void)dot_sink;

  std::printf("ALL MFEM DIRECT RATTLE FFI PARITY CHECKS PASSED\n");
  return 0;
}
