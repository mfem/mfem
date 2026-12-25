// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC.
// SPDX-License-Identifier: BSD-3-Clause
//
// MFEM Rattlecage Stage 1 Frozen Upstream Oracle & Pinned CPU-0 Baseline.
// Matches the exact contraction loop orders of:
//   - fem/integ/bilininteg_mass_pa.cpp -> SmemPAMassApply3D_Element<4,4,2,true>
//     (and cross-checks fallback PAMassApply3D_Element) in bilininteg_mass_kernels.hpp
//   - fem/integ/bilininteg_diffusion_pa.cpp -> SmemPADiffusionApply3D<4,4>
//     (and cross-checks fallback PADiffusionApply3D) in bilininteg_diffusion_kernels.hpp
//   - linalg/vector.cpp -> Vector::Add (axpy) and Vector::operator* (dot)
//
// Compile:
//   g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off gen_oracle.cpp -o gen_oracle
// Run:
//   taskset -c 0 ./gen_oracle <output_dir>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int D1D = 4;
constexpr int Q1D = 4;
constexpr int NE = 512;
constexpr int DOF_E = D1D * D1D * D1D;       // 64
constexpr int QPT_E = Q1D * Q1D * Q1D;       // 64
constexpr int TOTAL_DOF = DOF_E * NE;        // 32768
constexpr int TOTAL_QPT = QPT_E * NE;        // 32768
constexpr int SYMM_DIM = 6;                  // d00,d01,d02,d11,d12,d22
constexpr int TOTAL_DIFF_D = QPT_E * SYMM_DIM * NE; // 196608
constexpr int VEC_N = 65536;
constexpr int WARMUP_ROUNDS = 5;
constexpr int BENCH_ROUNDS = 25;

// Deterministic SplitMix64 PRNG for reproducible test fixtures.
struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform(double lo, double hi) {
    // 53-bit uniform in [0, 1)
    double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
  }
};

uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
void dump_bin(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    std::fprintf(stderr, "ERROR: cannot open %s for writing\n", path.c_str());
    std::exit(1);
  }
  f.write(reinterpret_cast<const char*>(v.data()),
          static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!f) {
    std::fprintf(stderr, "ERROR: write failed for %s\n", path.c_str());
    std::exit(1);
  }
}

void dump_scalar(const std::string& path, double v) {
  std::vector<double> tmp(1, v);
  dump_bin(path, tmp);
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
  __int128 d = to_ordered(ua) - to_ordered(ub);
  return static_cast<uint64_t>(d < 0 ? -d : d);
}

struct DiffStats {
  double max_abs = 0.0;
  double max_rel = 0.0;
  uint64_t max_ulp = 0;
};

DiffStats compare_vecs(const std::vector<double>& a,
                       const std::vector<double>& b) {
  DiffStats s;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = std::abs(a[i] - b[i]);
    double denom = std::max({1.0, std::abs(a[i]), std::abs(b[i])});
    s.max_abs = std::max(s.max_abs, d);
    s.max_rel = std::max(s.max_rel, d / denom);
    s.max_ulp = std::max(s.max_ulp, ulp_diff_f64(a[i], b[i]));
  }
  return s;
}

double median_ns(std::vector<double>& samples) {
  std::sort(samples.begin(), samples.end());
  size_t n = samples.size();
  return (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

// Prevent dead-code elimination of benchmark results.
template <typename T>
inline void do_not_optimize(T const& val) {
  asm volatile("" : : "r,m"(val) : "memory");
}

inline void clobber_memory() {
  asm volatile("" : : : "memory");
}

// Column-major index helpers matching mfem::DeviceTensor (linalg/dtensor.hpp).
inline int idx2(int i, int j, int s0) {
  return i + s0 * j;
}
inline int idx4(int i, int j, int k, int l, int s0, int s1, int s2) {
  return i + s0 * (j + s1 * (k + s2 * l));
}
inline int idx5(int i, int j, int k, int l, int m, int s0, int s1, int s2, int s3) {
  return i + s0 * (j + s1 * (k + s2 * (l + s3 * m)));
}

// Authentic Q3 (D1D=4) Gauss-Lobatto-Legendre Lagrange basis & derivative
// evaluated at 4-point Gauss-Legendre quadrature nodes on [-1, 1].
void build_q3_basis(std::vector<double>& B, std::vector<double>& G,
                    std::vector<double>& Bt, std::vector<double>& Gt,
                    std::array<double, Q1D>& wq) {
  const double s5 = std::sqrt(5.0);
  const std::array<double, D1D> xd = {-1.0, -1.0 / s5, 1.0 / s5, 1.0};

  const double r_lo = std::sqrt((3.0 - 2.0 * std::sqrt(6.0 / 5.0)) / 7.0);
  const double r_hi = std::sqrt((3.0 + 2.0 * std::sqrt(6.0 / 5.0)) / 7.0);
  const std::array<double, Q1D> xq = {-r_hi, -r_lo, r_lo, r_hi};
  const double s30 = std::sqrt(30.0);
  wq = {(18.0 - s30) / 36.0, (18.0 + s30) / 36.0,
        (18.0 + s30) / 36.0, (18.0 - s30) / 36.0};

  B.assign(Q1D * D1D, 0.0);
  G.assign(Q1D * D1D, 0.0);
  Bt.assign(D1D * Q1D, 0.0);
  Gt.assign(D1D * Q1D, 0.0);

  for (int q = 0; q < Q1D; ++q) {
    double x = xq[q];
    double sum_b = 0.0;
    double sum_g = 0.0;
    for (int d = 0; d < D1D; ++d) {
      double val = 1.0;
      for (int j = 0; j < D1D; ++j) {
        if (j == d) continue;
        val *= (x - xd[j]) / (xd[d] - xd[j]);
      }
      double der = 0.0;
      for (int k = 0; k < D1D; ++k) {
        if (k == d) continue;
        double term = 1.0 / (xd[d] - xd[k]);
        for (int j = 0; j < D1D; ++j) {
          if (j == d || j == k) continue;
          term *= (x - xd[j]) / (xd[d] - xd[j]);
        }
        der += term;
      }
      B[idx2(q, d, Q1D)] = val;
      G[idx2(q, d, Q1D)] = der;
      Bt[idx2(d, q, D1D)] = val;
      Gt[idx2(d, q, D1D)] = der;
      sum_b += val;
      sum_g += der;
    }
    if (std::abs(sum_b - 1.0) > 1e-13 || std::abs(sum_g) > 1e-13) {
      std::fprintf(stderr, "ERROR: basis sanity failed at q=%d (sum_b=%g, sum_g=%g)\n",
                   q, sum_b, sum_g);
      std::exit(1);
    }
  }
}

// Exact match to SmemPAMassApply3D_Element<4,4,2,true> on CPU (tbatch=1, tidz=0)
// from fem/integ/bilininteg_mass_kernels.hpp lines 810-1042.
void mfem_smem_pa_mass_apply_3d(int ne, const double* b_, const double* d_,
                                const double* x_, double* y_) {
  for (int e = 0; e < ne; ++e) {
    double B[Q1D][D1D];
    double Bt[D1D][Q1D];
    double X[D1D][D1D][D1D];
    double DDQ[D1D][D1D][Q1D];
    double DQQ[D1D][Q1D][Q1D];
    double QQQ[Q1D][Q1D][Q1D];
    double QQD[Q1D][Q1D][D1D];
    double QDD[Q1D][D1D][D1D];

    for (int dy = 0; dy < D1D; ++dy) {
      for (int dx = 0; dx < D1D; ++dx) {
        for (int dz = 0; dz < D1D; ++dz) {
          X[dz][dy][dx] = x_[idx4(dx, dy, dz, e, D1D, D1D, D1D)];
        }
      }
      for (int qx = 0; qx < Q1D; ++qx) {
        B[qx][dy] = b_[idx2(qx, dy, Q1D)];
      }
    }
    for (int dy = 0; dy < D1D; ++dy) {
      for (int qx = 0; qx < Q1D; ++qx) {
        double u[D1D];
        for (int dz = 0; dz < D1D; ++dz) { u[dz] = 0.0; }
        for (int dx = 0; dx < D1D; ++dx) {
          for (int dz = 0; dz < D1D; ++dz) {
            u[dz] += X[dz][dy][dx] * B[qx][dx];
          }
        }
        for (int dz = 0; dz < D1D; ++dz) {
          DDQ[dz][dy][qx] = u[dz];
        }
      }
    }
    for (int qy = 0; qy < Q1D; ++qy) {
      for (int qx = 0; qx < Q1D; ++qx) {
        double u[D1D];
        for (int dz = 0; dz < D1D; ++dz) { u[dz] = 0.0; }
        for (int dy = 0; dy < D1D; ++dy) {
          for (int dz = 0; dz < D1D; ++dz) {
            u[dz] += DDQ[dz][dy][qx] * B[qy][dy];
          }
        }
        for (int dz = 0; dz < D1D; ++dz) {
          DQQ[dz][qy][qx] = u[dz];
        }
      }
    }
    for (int qy = 0; qy < Q1D; ++qy) {
      for (int qx = 0; qx < Q1D; ++qx) {
        double u[Q1D];
        for (int qz = 0; qz < Q1D; ++qz) { u[qz] = 0.0; }
        for (int dz = 0; dz < D1D; ++dz) {
          for (int qz = 0; qz < Q1D; ++qz) {
            u[qz] += DQQ[dz][qy][qx] * B[qz][dz];
          }
        }
        for (int qz = 0; qz < Q1D; ++qz) {
          QQQ[qz][qy][qx] = u[qz] * d_[idx4(qx, qy, qz, e, Q1D, Q1D, Q1D)];
        }
      }
    }
    for (int di = 0; di < D1D; ++di) {
      for (int q = 0; q < Q1D; ++q) {
        Bt[di][q] = b_[idx2(q, di, Q1D)];
      }
    }
    for (int qy = 0; qy < Q1D; ++qy) {
      for (int dx = 0; dx < D1D; ++dx) {
        double u[Q1D];
        for (int qz = 0; qz < Q1D; ++qz) { u[qz] = 0.0; }
        for (int qx = 0; qx < Q1D; ++qx) {
          for (int qz = 0; qz < Q1D; ++qz) {
            u[qz] += QQQ[qz][qy][qx] * Bt[dx][qx];
          }
        }
        for (int qz = 0; qz < Q1D; ++qz) {
          QQD[qz][qy][dx] = u[qz];
        }
      }
    }
    for (int dy = 0; dy < D1D; ++dy) {
      for (int dx = 0; dx < D1D; ++dx) {
        double u[Q1D];
        for (int qz = 0; qz < Q1D; ++qz) { u[qz] = 0.0; }
        for (int qy = 0; qy < Q1D; ++qy) {
          for (int qz = 0; qz < Q1D; ++qz) {
            u[qz] += QQD[qz][qy][dx] * Bt[dy][qy];
          }
        }
        for (int qz = 0; qz < Q1D; ++qz) {
          QDD[qz][dy][dx] = u[qz];
        }
      }
    }
    for (int dy = 0; dy < D1D; ++dy) {
      for (int dx = 0; dx < D1D; ++dx) {
        double u[D1D];
        for (int dz = 0; dz < D1D; ++dz) { u[dz] = 0.0; }
        for (int qz = 0; qz < Q1D; ++qz) {
          for (int dz = 0; dz < D1D; ++dz) {
            u[dz] += QDD[qz][dy][dx] * Bt[dz][qz];
          }
        }
        for (int dz = 0; dz < D1D; ++dz) {
          y_[idx4(dx, dy, dz, e, D1D, D1D, D1D)] += u[dz];
        }
      }
    }
  }
}

// Fallback PAMassApply3D_Element loop order (bilininteg_mass_kernels.hpp lines 659-806)
// for cross-check only.
void mfem_fallback_pa_mass_apply_3d(int ne, const double* b_, const double* bt_,
                                    const double* d_, const double* x_, double* y_) {
  for (int e = 0; e < ne; ++e) {
    double sol_xyz[Q1D][Q1D][Q1D];
    for (int qz = 0; qz < Q1D; ++qz)
      for (int qy = 0; qy < Q1D; ++qy)
        for (int qx = 0; qx < Q1D; ++qx)
          sol_xyz[qz][qy][qx] = 0.0;

    for (int dz = 0; dz < D1D; ++dz) {
      double sol_xy[Q1D][Q1D];
      for (int qy = 0; qy < Q1D; ++qy)
        for (int qx = 0; qx < Q1D; ++qx)
          sol_xy[qy][qx] = 0.0;
      for (int dy = 0; dy < D1D; ++dy) {
        double sol_x[Q1D];
        for (int qx = 0; qx < Q1D; ++qx) sol_x[qx] = 0.0;
        for (int dx = 0; dx < D1D; ++dx) {
          const double s = x_[idx4(dx, dy, dz, e, D1D, D1D, D1D)];
          for (int qx = 0; qx < Q1D; ++qx) {
            sol_x[qx] += b_[idx2(qx, dx, Q1D)] * s;
          }
        }
        for (int qy = 0; qy < Q1D; ++qy) {
          const double wy = b_[idx2(qy, dy, Q1D)];
          for (int qx = 0; qx < Q1D; ++qx) {
            sol_xy[qy][qx] += wy * sol_x[qx];
          }
        }
      }
      for (int qz = 0; qz < Q1D; ++qz) {
        const double wz = b_[idx2(qz, dz, Q1D)];
        for (int qy = 0; qy < Q1D; ++qy)
          for (int qx = 0; qx < Q1D; ++qx)
            sol_xyz[qz][qy][qx] += wz * sol_xy[qy][qx];
      }
    }
    for (int qz = 0; qz < Q1D; ++qz)
      for (int qy = 0; qy < Q1D; ++qy)
        for (int qx = 0; qx < Q1D; ++qx)
          sol_xyz[qz][qy][qx] *= d_[idx4(qx, qy, qz, e, Q1D, Q1D, Q1D)];

    for (int qz = 0; qz < Q1D; ++qz) {
      double sol_xy[D1D][D1D];
      for (int dy = 0; dy < D1D; ++dy)
        for (int dx = 0; dx < D1D; ++dx)
          sol_xy[dy][dx] = 0.0;
      for (int qy = 0; qy < Q1D; ++qy) {
        double sol_x[D1D];
        for (int dx = 0; dx < D1D; ++dx) sol_x[dx] = 0.0;
        for (int qx = 0; qx < Q1D; ++qx) {
          const double s = sol_xyz[qz][qy][qx];
          for (int dx = 0; dx < D1D; ++dx) {
            sol_x[dx] += bt_[idx2(dx, qx, D1D)] * s;
          }
        }
        for (int dy = 0; dy < D1D; ++dy) {
          const double wy = bt_[idx2(dy, qy, D1D)];
          for (int dx = 0; dx < D1D; ++dx) {
            sol_xy[dy][dx] += wy * sol_x[dx];
          }
        }
      }
      for (int dz = 0; dz < D1D; ++dz) {
        const double wz = bt_[idx2(dz, qz, D1D)];
        for (int dy = 0; dy < D1D; ++dy)
          for (int dx = 0; dx < D1D; ++dx)
            y_[idx4(dx, dy, dz, e, D1D, D1D, D1D)] += wz * sol_xy[dy][dx];
      }
    }
  }
}

// Exact match to SmemPADiffusionApply3D<4,4> (symmetric=true) on CPU
// from fem/integ/bilininteg_diffusion_kernels.hpp lines 990-1215.
void mfem_smem_pa_diffusion_apply_3d(int ne, const double* b_, const double* g_,
                                     const double* d_, const double* x_, double* y_) {
  for (int e = 0; e < ne; ++e) {
    double B[Q1D][D1D];
    double G[Q1D][D1D];
    double Bt[D1D][Q1D];
    double Gt[D1D][Q1D];
    double X[D1D][D1D][D1D];
    double DDQ0[D1D][D1D][Q1D];
    double DDQ1[D1D][D1D][Q1D];
    double DQQ0[D1D][Q1D][Q1D];
    double DQQ1[D1D][Q1D][Q1D];
    double DQQ2[D1D][Q1D][Q1D];
    double QQQ0[Q1D][Q1D][Q1D];
    double QQQ1[Q1D][Q1D][Q1D];
    double QQQ2[Q1D][Q1D][Q1D];
    double QQD0[Q1D][Q1D][D1D];
    double QQD1[Q1D][Q1D][D1D];
    double QQD2[Q1D][Q1D][D1D];
    double QDD0[Q1D][D1D][D1D];
    double QDD1[Q1D][D1D][D1D];
    double QDD2[Q1D][D1D][D1D];

    for (int dz = 0; dz < D1D; ++dz)
      for (int dy = 0; dy < D1D; ++dy)
        for (int dx = 0; dx < D1D; ++dx)
          X[dz][dy][dx] = x_[idx4(dx, dy, dz, e, D1D, D1D, D1D)];

    for (int dy = 0; dy < D1D; ++dy) {
      for (int qx = 0; qx < Q1D; ++qx) {
        B[qx][dy] = b_[idx2(qx, dy, Q1D)];
        G[qx][dy] = g_[idx2(qx, dy, Q1D)];
      }
    }
    for (int dz = 0; dz < D1D; ++dz) {
      for (int dy = 0; dy < D1D; ++dy) {
        for (int qx = 0; qx < Q1D; ++qx) {
          double u = 0.0, v = 0.0;
          for (int dx = 0; dx < D1D; ++dx) {
            const double coords = X[dz][dy][dx];
            u += coords * B[qx][dx];
            v += coords * G[qx][dx];
          }
          DDQ0[dz][dy][qx] = u;
          DDQ1[dz][dy][qx] = v;
        }
      }
    }
    for (int dz = 0; dz < D1D; ++dz) {
      for (int qy = 0; qy < Q1D; ++qy) {
        for (int qx = 0; qx < Q1D; ++qx) {
          double u = 0.0, v = 0.0, w = 0.0;
          for (int dy = 0; dy < D1D; ++dy) {
            u += DDQ1[dz][dy][qx] * B[qy][dy];
            v += DDQ0[dz][dy][qx] * G[qy][dy];
            w += DDQ0[dz][dy][qx] * B[qy][dy];
          }
          DQQ0[dz][qy][qx] = u;
          DQQ1[dz][qy][qx] = v;
          DQQ2[dz][qy][qx] = w;
        }
      }
    }
    for (int qz = 0; qz < Q1D; ++qz) {
      for (int qy = 0; qy < Q1D; ++qy) {
        for (int qx = 0; qx < Q1D; ++qx) {
          double u = 0.0, v = 0.0, w = 0.0;
          for (int dz = 0; dz < D1D; ++dz) {
            u += DQQ0[dz][qy][qx] * B[qz][dz];
            v += DQQ1[dz][qy][qx] * B[qz][dz];
            w += DQQ2[dz][qy][qx] * G[qz][dz];
          }
          const double O11 = d_[idx5(qx, qy, qz, 0, e, Q1D, Q1D, Q1D, SYMM_DIM)];
          const double O12 = d_[idx5(qx, qy, qz, 1, e, Q1D, Q1D, Q1D, SYMM_DIM)];
          const double O13 = d_[idx5(qx, qy, qz, 2, e, Q1D, Q1D, Q1D, SYMM_DIM)];
          const double O21 = O12;
          const double O22 = d_[idx5(qx, qy, qz, 3, e, Q1D, Q1D, Q1D, SYMM_DIM)];
          const double O23 = d_[idx5(qx, qy, qz, 4, e, Q1D, Q1D, Q1D, SYMM_DIM)];
          const double O31 = O13;
          const double O32 = O23;
          const double O33 = d_[idx5(qx, qy, qz, 5, e, Q1D, Q1D, Q1D, SYMM_DIM)];
          const double gX = u;
          const double gY = v;
          const double gZ = w;
          QQQ0[qz][qy][qx] = (O11 * gX) + (O12 * gY) + (O13 * gZ);
          QQQ1[qz][qy][qx] = (O21 * gX) + (O22 * gY) + (O23 * gZ);
          QQQ2[qz][qy][qx] = (O31 * gX) + (O32 * gY) + (O33 * gZ);
        }
      }
    }
    for (int dy = 0; dy < D1D; ++dy) {
      for (int qx = 0; qx < Q1D; ++qx) {
        Bt[dy][qx] = b_[idx2(qx, dy, Q1D)];
        Gt[dy][qx] = g_[idx2(qx, dy, Q1D)];
      }
    }
    for (int qz = 0; qz < Q1D; ++qz) {
      for (int qy = 0; qy < Q1D; ++qy) {
        for (int dx = 0; dx < D1D; ++dx) {
          double u = 0.0, v = 0.0, w = 0.0;
          for (int qx = 0; qx < Q1D; ++qx) {
            u += QQQ0[qz][qy][qx] * Gt[dx][qx];
            v += QQQ1[qz][qy][qx] * Bt[dx][qx];
            w += QQQ2[qz][qy][qx] * Bt[dx][qx];
          }
          QQD0[qz][qy][dx] = u;
          QQD1[qz][qy][dx] = v;
          QQD2[qz][qy][dx] = w;
        }
      }
    }
    for (int qz = 0; qz < Q1D; ++qz) {
      for (int dy = 0; dy < D1D; ++dy) {
        for (int dx = 0; dx < D1D; ++dx) {
          double u = 0.0, v = 0.0, w = 0.0;
          for (int qy = 0; qy < Q1D; ++qy) {
            u += QQD0[qz][qy][dx] * Bt[dy][qy];
            v += QQD1[qz][qy][dx] * Gt[dy][qy];
            w += QQD2[qz][qy][dx] * Bt[dy][qy];
          }
          QDD0[qz][dy][dx] = u;
          QDD1[qz][dy][dx] = v;
          QDD2[qz][dy][dx] = w;
        }
      }
    }
    for (int dz = 0; dz < D1D; ++dz) {
      for (int dy = 0; dy < D1D; ++dy) {
        for (int dx = 0; dx < D1D; ++dx) {
          double u = 0.0, v = 0.0, w = 0.0;
          for (int qz = 0; qz < Q1D; ++qz) {
            u += QDD0[qz][dy][dx] * Bt[dz][qz];
            v += QDD1[qz][dy][dx] * Bt[dz][qz];
            w += QDD2[qz][dy][dx] * Gt[dz][qz];
          }
          y_[idx4(dx, dy, dz, e, D1D, D1D, D1D)] += (u + v + w);
        }
      }
    }
  }
}

// Fallback PADiffusionApply3D loop order (bilininteg_diffusion_kernels.hpp lines 797-986)
// for cross-check only.
void mfem_fallback_pa_diffusion_apply_3d(int ne, const double* b_, const double* g_,
                                         const double* bt_, const double* gt_,
                                         const double* d_, const double* x_, double* y_) {
  for (int e = 0; e < ne; ++e) {
    double grad[Q1D][Q1D][Q1D][3];
    for (int qz = 0; qz < Q1D; ++qz)
      for (int qy = 0; qy < Q1D; ++qy)
        for (int qx = 0; qx < Q1D; ++qx) {
          grad[qz][qy][qx][0] = 0.0;
          grad[qz][qy][qx][1] = 0.0;
          grad[qz][qy][qx][2] = 0.0;
        }

    for (int dz = 0; dz < D1D; ++dz) {
      double gradXY[Q1D][Q1D][3];
      for (int qy = 0; qy < Q1D; ++qy)
        for (int qx = 0; qx < Q1D; ++qx) {
          gradXY[qy][qx][0] = 0.0;
          gradXY[qy][qx][1] = 0.0;
          gradXY[qy][qx][2] = 0.0;
        }
      for (int dy = 0; dy < D1D; ++dy) {
        double gradX[Q1D][2];
        for (int qx = 0; qx < Q1D; ++qx) {
          gradX[qx][0] = 0.0;
          gradX[qx][1] = 0.0;
        }
        for (int dx = 0; dx < D1D; ++dx) {
          const double s = x_[idx4(dx, dy, dz, e, D1D, D1D, D1D)];
          for (int qx = 0; qx < Q1D; ++qx) {
            gradX[qx][0] += s * b_[idx2(qx, dx, Q1D)];
            gradX[qx][1] += s * g_[idx2(qx, dx, Q1D)];
          }
        }
        for (int qy = 0; qy < Q1D; ++qy) {
          const double wy = b_[idx2(qy, dy, Q1D)];
          const double wDy = g_[idx2(qy, dy, Q1D)];
          for (int qx = 0; qx < Q1D; ++qx) {
            const double wx = gradX[qx][0];
            const double wDx = gradX[qx][1];
            gradXY[qy][qx][0] += wDx * wy;
            gradXY[qy][qx][1] += wx * wDy;
            gradXY[qy][qx][2] += wx * wy;
          }
        }
      }
      for (int qz = 0; qz < Q1D; ++qz) {
        const double wz = b_[idx2(qz, dz, Q1D)];
        const double wDz = g_[idx2(qz, dz, Q1D)];
        for (int qy = 0; qy < Q1D; ++qy)
          for (int qx = 0; qx < Q1D; ++qx) {
            grad[qz][qy][qx][0] += gradXY[qy][qx][0] * wz;
            grad[qz][qy][qx][1] += gradXY[qy][qx][1] * wz;
            grad[qz][qy][qx][2] += gradXY[qy][qx][2] * wDz;
          }
      }
    }
    for (int qz = 0; qz < Q1D; ++qz)
      for (int qy = 0; qy < Q1D; ++qy)
        for (int qx = 0; qx < Q1D; ++qx) {
          const int q = qx + (qy + qz * Q1D) * Q1D;
          const double O11 = d_[q + QPT_E * (0 + SYMM_DIM * e)];
          const double O12 = d_[q + QPT_E * (1 + SYMM_DIM * e)];
          const double O13 = d_[q + QPT_E * (2 + SYMM_DIM * e)];
          const double O21 = O12;
          const double O22 = d_[q + QPT_E * (3 + SYMM_DIM * e)];
          const double O23 = d_[q + QPT_E * (4 + SYMM_DIM * e)];
          const double O31 = O13;
          const double O32 = O23;
          const double O33 = d_[q + QPT_E * (5 + SYMM_DIM * e)];
          const double gX = grad[qz][qy][qx][0];
          const double gY = grad[qz][qy][qx][1];
          const double gZ = grad[qz][qy][qx][2];
          grad[qz][qy][qx][0] = (O11 * gX) + (O12 * gY) + (O13 * gZ);
          grad[qz][qy][qx][1] = (O21 * gX) + (O22 * gY) + (O23 * gZ);
          grad[qz][qy][qx][2] = (O31 * gX) + (O32 * gY) + (O33 * gZ);
        }

    for (int qz = 0; qz < Q1D; ++qz) {
      double gradXY[D1D][D1D][3];
      for (int dy = 0; dy < D1D; ++dy)
        for (int dx = 0; dx < D1D; ++dx) {
          gradXY[dy][dx][0] = 0.0;
          gradXY[dy][dx][1] = 0.0;
          gradXY[dy][dx][2] = 0.0;
        }
      for (int qy = 0; qy < Q1D; ++qy) {
        double gradX[D1D][3];
        for (int dx = 0; dx < D1D; ++dx) {
          gradX[dx][0] = 0.0;
          gradX[dx][1] = 0.0;
          gradX[dx][2] = 0.0;
        }
        for (int qx = 0; qx < Q1D; ++qx) {
          const double gX = grad[qz][qy][qx][0];
          const double gY = grad[qz][qy][qx][1];
          const double gZ = grad[qz][qy][qx][2];
          for (int dx = 0; dx < D1D; ++dx) {
            const double wx = bt_[idx2(dx, qx, D1D)];
            const double wDx = gt_[idx2(dx, qx, D1D)];
            gradX[dx][0] += gX * wDx;
            gradX[dx][1] += gY * wx;
            gradX[dx][2] += gZ * wx;
          }
        }
        for (int dy = 0; dy < D1D; ++dy) {
          const double wy = bt_[idx2(dy, qy, D1D)];
          const double wDy = gt_[idx2(dy, qy, D1D)];
          for (int dx = 0; dx < D1D; ++dx) {
            gradXY[dy][dx][0] += gradX[dx][0] * wy;
            gradXY[dy][dx][1] += gradX[dx][1] * wDy;
            gradXY[dy][dx][2] += gradX[dx][2] * wy;
          }
        }
      }
      for (int dz = 0; dz < D1D; ++dz) {
        const double wz = bt_[idx2(dz, qz, D1D)];
        const double wDz = gt_[idx2(dz, qz, D1D)];
        for (int dy = 0; dy < D1D; ++dy)
          for (int dx = 0; dx < D1D; ++dx)
            y_[idx4(dx, dy, dz, e, D1D, D1D, D1D)] +=
                ((gradXY[dy][dx][0] * wz) +
                 (gradXY[dy][dx][1] * wz) +
                 (gradXY[dy][dx][2] * wDz));
      }
    }
  }
}

// Exact match to Vector::Add (linalg/vector.cpp:340).
void mfem_vec_axpy(int n, double alpha, const double* x, double* y) {
  for (int i = 0; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

// Exact match to Vector::operator* CPU serial SumReducer (linalg/vector.cpp:1104-1108).
double mfem_vec_dot(int n, const double* x, const double* y) {
  double r = 0.0;
  for (int i = 0; i < n; ++i) {
    r += x[i] * y[i];
  }
  return r;
}

template <typename Fn>
double bench_median_ns(Fn&& fn) {
  for (int r = 0; r < WARMUP_ROUNDS; ++r) {
    fn();
  }
  std::vector<double> samples;
  samples.reserve(BENCH_ROUNDS);
  for (int r = 0; r < BENCH_ROUNDS; ++r) {
    clobber_memory();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    clobber_memory();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    samples.push_back(ns);
  }
  return median_ns(samples);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <output_dir>\n", argv[0]);
    return 1;
  }
  const std::string out_dir = argv[1];

  // 1. Build Q3 GLL->GL 1D basis/gradient matrices.
  std::vector<double> B, G, Bt, Gt;
  std::array<double, Q1D> wq{};
  build_q3_basis(B, G, Bt, Gt, wq);

  // 2. Deterministic test fixtures.
  SplitMix64 rng_mass(0x4D46454D5F4D4153ULL); // "MFEM_MAS"
  SplitMix64 rng_diff(0x4D46454D5F444946ULL); // "MFEM_DIF"
  SplitMix64 rng_vec(0x4D46454D5F564543ULL);  // "MFEM_VEC"

  std::vector<double> mass_D(TOTAL_QPT);
  std::vector<double> mass_X(TOTAL_DOF);
  std::vector<double> mass_Y0(TOTAL_DOF);
  for (int e = 0; e < NE; ++e) {
    for (int qz = 0; qz < Q1D; ++qz) {
      for (int qy = 0; qy < Q1D; ++qy) {
        for (int qx = 0; qx < Q1D; ++qx) {
          double detJ = rng_mass.uniform(0.5, 2.5);
          double coeff = rng_mass.uniform(0.8, 1.8);
          mass_D[idx4(qx, qy, qz, e, Q1D, Q1D, Q1D)] =
              wq[qx] * wq[qy] * wq[qz] * coeff * detJ;
        }
      }
    }
    for (int i = 0; i < DOF_E; ++i) {
      mass_X[e * DOF_E + i] = rng_mass.uniform(-1.5, 1.5);
      mass_Y0[e * DOF_E + i] = rng_mass.uniform(-0.25, 0.25);
    }
  }

  std::vector<double> diff_D(TOTAL_DIFF_D);
  std::vector<double> diff_X(TOTAL_DOF);
  std::vector<double> diff_Y0(TOTAL_DOF);
  for (int e = 0; e < NE; ++e) {
    for (int qz = 0; qz < Q1D; ++qz) {
      for (int qy = 0; qy < Q1D; ++qy) {
        for (int qx = 0; qx < Q1D; ++qx) {
          // Construct strictly SPD symmetric 3x3 metric tensor M * M^T + c * I
          // scaled by quadrature weight.
          double m[3][3];
          for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
              m[r][c] = rng_diff.uniform(-0.5, 0.5);
          double w = wq[qx] * wq[qy] * wq[qz];
          double diag = 0.75;
          double d00 = w * (m[0][0]*m[0][0] + m[0][1]*m[0][1] + m[0][2]*m[0][2] + diag);
          double d01 = w * (m[0][0]*m[1][0] + m[0][1]*m[1][1] + m[0][2]*m[1][2]);
          double d02 = w * (m[0][0]*m[2][0] + m[0][1]*m[2][1] + m[0][2]*m[2][2]);
          double d11 = w * (m[1][0]*m[1][0] + m[1][1]*m[1][1] + m[1][2]*m[1][2] + diag);
          double d12 = w * (m[1][0]*m[2][0] + m[1][1]*m[2][1] + m[1][2]*m[2][2]);
          double d22 = w * (m[2][0]*m[2][0] + m[2][1]*m[2][1] + m[2][2]*m[2][2] + diag);
          diff_D[idx5(qx, qy, qz, 0, e, Q1D, Q1D, Q1D, SYMM_DIM)] = d00;
          diff_D[idx5(qx, qy, qz, 1, e, Q1D, Q1D, Q1D, SYMM_DIM)] = d01;
          diff_D[idx5(qx, qy, qz, 2, e, Q1D, Q1D, Q1D, SYMM_DIM)] = d02;
          diff_D[idx5(qx, qy, qz, 3, e, Q1D, Q1D, Q1D, SYMM_DIM)] = d11;
          diff_D[idx5(qx, qy, qz, 4, e, Q1D, Q1D, Q1D, SYMM_DIM)] = d12;
          diff_D[idx5(qx, qy, qz, 5, e, Q1D, Q1D, Q1D, SYMM_DIM)] = d22;
        }
      }
    }
    for (int i = 0; i < DOF_E; ++i) {
      diff_X[e * DOF_E + i] = rng_diff.uniform(-1.5, 1.5);
      diff_Y0[e * DOF_E + i] = rng_diff.uniform(-0.25, 0.25);
    }
  }

  const double vec_alpha = 1.375421875; // non-trivial exact dyadic double
  std::vector<double> vec_x(VEC_N);
  std::vector<double> vec_y0(VEC_N);
  for (int i = 0; i < VEC_N; ++i) {
    vec_x[i] = rng_vec.uniform(-2.0, 2.0);
    vec_y0[i] = rng_vec.uniform(-2.0, 2.0);
  }

  // 3. Compute frozen references (dispatched <3,4,4> SmemPA* + fallback cross-checks).
  std::vector<double> ref_mass_Y = mass_Y0;
  mfem_smem_pa_mass_apply_3d(NE, B.data(), mass_D.data(), mass_X.data(), ref_mass_Y.data());
  std::vector<double> chk_mass_Y = mass_Y0;
  mfem_fallback_pa_mass_apply_3d(NE, B.data(), Bt.data(), mass_D.data(), mass_X.data(), chk_mass_Y.data());
  DiffStats ds_mass = compare_vecs(ref_mass_Y, chk_mass_Y);

  std::vector<double> ref_diff_Y = diff_Y0;
  mfem_smem_pa_diffusion_apply_3d(NE, B.data(), G.data(), diff_D.data(), diff_X.data(), ref_diff_Y.data());
  std::vector<double> chk_diff_Y = diff_Y0;
  mfem_fallback_pa_diffusion_apply_3d(NE, B.data(), G.data(), Bt.data(), Gt.data(), diff_D.data(), diff_X.data(), chk_diff_Y.data());
  DiffStats ds_diff = compare_vecs(ref_diff_Y, chk_diff_Y);

  std::vector<double> ref_vec_axpy = vec_y0;
  mfem_vec_axpy(VEC_N, vec_alpha, vec_x.data(), ref_vec_axpy.data());
  double ref_vec_dot = mfem_vec_dot(VEC_N, vec_x.data(), vec_y0.data());

  // 4. Dump binary oracle files.
  dump_bin(out_dir + "/in_mass_B.bin", B);
  dump_bin(out_dir + "/in_mass_Bt.bin", Bt);
  dump_bin(out_dir + "/in_mass_D.bin", mass_D);
  dump_bin(out_dir + "/in_mass_X.bin", mass_X);
  dump_bin(out_dir + "/in_mass_Y0.bin", mass_Y0);
  dump_bin(out_dir + "/ref_mass_Y.bin", ref_mass_Y);

  dump_bin(out_dir + "/in_diff_B.bin", B);
  dump_bin(out_dir + "/in_diff_G.bin", G);
  dump_bin(out_dir + "/in_diff_Bt.bin", Bt);
  dump_bin(out_dir + "/in_diff_Gt.bin", Gt);
  dump_bin(out_dir + "/in_diff_D.bin", diff_D);
  dump_bin(out_dir + "/in_diff_X.bin", diff_X);
  dump_bin(out_dir + "/in_diff_Y0.bin", diff_Y0);
  dump_bin(out_dir + "/ref_diff_Y.bin", ref_diff_Y);

  dump_scalar(out_dir + "/in_vec_alpha.bin", vec_alpha);
  dump_bin(out_dir + "/in_vec_x.bin", vec_x);
  dump_bin(out_dir + "/in_vec_y0.bin", vec_y0);
  dump_bin(out_dir + "/ref_vec_axpy.bin", ref_vec_axpy);
  dump_scalar(out_dir + "/ref_vec_dot.bin", ref_vec_dot);

  // 5. Pinned CPU-0 shipped baseline benchmarks (5 warmup + 25 timed rounds).
  std::vector<double> work_mass_Y(TOTAL_DOF);
  double ns_mass_smem = bench_median_ns([&]() {
    std::memcpy(work_mass_Y.data(), mass_Y0.data(), TOTAL_DOF * sizeof(double));
    mfem_smem_pa_mass_apply_3d(NE, B.data(), mass_D.data(), mass_X.data(), work_mass_Y.data());
    do_not_optimize(work_mass_Y[0]);
  });
  double ns_mass_smem_pure = bench_median_ns([&]() {
    mfem_smem_pa_mass_apply_3d(NE, B.data(), mass_D.data(), mass_X.data(), work_mass_Y.data());
    do_not_optimize(work_mass_Y[0]);
  });
  double ns_mass_fb_pure = bench_median_ns([&]() {
    mfem_fallback_pa_mass_apply_3d(NE, B.data(), Bt.data(), mass_D.data(), mass_X.data(), work_mass_Y.data());
    do_not_optimize(work_mass_Y[0]);
  });

  std::vector<double> work_diff_Y(TOTAL_DOF);
  double ns_diff_smem = bench_median_ns([&]() {
    std::memcpy(work_diff_Y.data(), diff_Y0.data(), TOTAL_DOF * sizeof(double));
    mfem_smem_pa_diffusion_apply_3d(NE, B.data(), G.data(), diff_D.data(), diff_X.data(), work_diff_Y.data());
    do_not_optimize(work_diff_Y[0]);
  });
  double ns_diff_smem_pure = bench_median_ns([&]() {
    mfem_smem_pa_diffusion_apply_3d(NE, B.data(), G.data(), diff_D.data(), diff_X.data(), work_diff_Y.data());
    do_not_optimize(work_diff_Y[0]);
  });
  double ns_diff_fb_pure = bench_median_ns([&]() {
    mfem_fallback_pa_diffusion_apply_3d(NE, B.data(), G.data(), Bt.data(), Gt.data(), diff_D.data(), diff_X.data(), work_diff_Y.data());
    do_not_optimize(work_diff_Y[0]);
  });

  std::vector<double> work_vec_y = vec_y0;
  double ns_axpy = bench_median_ns([&]() {
    mfem_vec_axpy(VEC_N, vec_alpha, vec_x.data(), work_vec_y.data());
    do_not_optimize(work_vec_y[0]);
  });
  double dot_sink = 0.0;
  double ns_dot = bench_median_ns([&]() {
    dot_sink = mfem_vec_dot(VEC_N, vec_x.data(), vec_y0.data());
    do_not_optimize(dot_sink);
  });

  // 6. Report hashes, cross-checks, and timings.
  uint64_t dot_bits = 0;
  std::memcpy(&dot_bits, &ref_vec_dot, 8);

  std::printf("=== MFEM Stage 1 Oracle & CPU-0 Baseline (NE=%d, D1D=%d, Q1D=%d, VEC_N=%d, rounds=%d) ===\n",
              NE, D1D, Q1D, VEC_N, BENCH_ROUNDS);
  std::printf("FNV-1a hashes:\n");
  std::printf("  ref_mass_Y.bin    = 0x%016llx\n", (unsigned long long)fnv1a_bytes(ref_mass_Y.data(), ref_mass_Y.size() * 8));
  std::printf("  ref_diff_Y.bin    = 0x%016llx\n", (unsigned long long)fnv1a_bytes(ref_diff_Y.data(), ref_diff_Y.size() * 8));
  std::printf("  ref_vec_axpy.bin  = 0x%016llx\n", (unsigned long long)fnv1a_bytes(ref_vec_axpy.data(), ref_vec_axpy.size() * 8));
  std::printf("  ref_vec_dot.bin   = 0x%016llx (val=%.17g, bits=0x%016llx)\n",
              (unsigned long long)fnv1a_bytes(&ref_vec_dot, 8),
              ref_vec_dot,
              (unsigned long long)dot_bits);
  std::printf("  in_mass_B.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(B.data(), B.size() * 8));
  std::printf("  in_diff_G.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(G.data(), G.size() * 8));
  std::printf("  in_mass_D.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(mass_D.data(), mass_D.size() * 8));
  std::printf("  in_diff_D.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(diff_D.data(), diff_D.size() * 8));
  std::printf("  in_mass_X.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(mass_X.data(), mass_X.size() * 8));
  std::printf("  in_diff_X.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(diff_X.data(), diff_X.size() * 8));
  std::printf("  in_vec_x.bin      = 0x%016llx\n", (unsigned long long)fnv1a_bytes(vec_x.data(), vec_x.size() * 8));
  std::printf("  in_vec_y0.bin     = 0x%016llx\n", (unsigned long long)fnv1a_bytes(vec_y0.data(), vec_y0.size() * 8));

  std::printf("\nCross-check SmemPA (dispatched <3,4,4>) vs Fallback PA:\n");
  std::printf("  PAMassApply3D     : max_abs=%.3e max_rel=%.3e max_ulp=%llu\n",
              ds_mass.max_abs, ds_mass.max_rel, (unsigned long long)ds_mass.max_ulp);
  std::printf("  PADiffusionApply3D: max_abs=%.3e max_rel=%.3e max_ulp=%llu\n",
              ds_diff.max_abs, ds_diff.max_rel, (unsigned long long)ds_diff.max_ulp);

  std::printf("\nPinned CPU-0 Baseline Timings (median of %d rounds, -O3 -march=znver4 -fno-fast-math -ffp-contract=off):\n",
              BENCH_ROUNDS);
  std::printf("  SmemPAMassApply3D (pure)       : %10.2f us | %8.2f ns/elem | %7.2f ns/dof\n",
              ns_mass_smem_pure / 1e3, ns_mass_smem_pure / NE, ns_mass_smem_pure / TOTAL_DOF);
  std::printf("  SmemPAMassApply3D (+memcpy Y0) : %10.2f us | %8.2f ns/elem | %7.2f ns/dof\n",
              ns_mass_smem / 1e3, ns_mass_smem / NE, ns_mass_smem / TOTAL_DOF);
  std::printf("  PAMassApply3D fallback (pure)  : %10.2f us | %8.2f ns/elem | %7.2f ns/dof\n",
              ns_mass_fb_pure / 1e3, ns_mass_fb_pure / NE, ns_mass_fb_pure / TOTAL_DOF);
  std::printf("  SmemPADiffusionApply3D (pure)  : %10.2f us | %8.2f ns/elem | %7.2f ns/dof\n",
              ns_diff_smem_pure / 1e3, ns_diff_smem_pure / NE, ns_diff_smem_pure / TOTAL_DOF);
  std::printf("  SmemPADiffusionApply3D (+cpyY0): %10.2f us | %8.2f ns/elem | %7.2f ns/dof\n",
              ns_diff_smem / 1e3, ns_diff_smem / NE, ns_diff_smem / TOTAL_DOF);
  std::printf("  PADiffusionApply3D fb (pure)   : %10.2f us | %8.2f ns/elem | %7.2f ns/dof\n",
              ns_diff_fb_pure / 1e3, ns_diff_fb_pure / NE, ns_diff_fb_pure / TOTAL_DOF);
  std::printf("  Vector axpy (N=%d)          : %10.2f us | %7.4f ns/elem\n",
              VEC_N, ns_axpy / 1e3, ns_axpy / VEC_N);
  std::printf("  Vector dot  (N=%d)          : %10.2f us | %7.4f ns/elem\n",
              VEC_N, ns_dot / 1e3, ns_dot / VEC_N);

  return 0;
}
