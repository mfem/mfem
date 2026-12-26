// SPDX-License-Identifier: BSD-3-Clause
// C ABI header for libmfem_rattle.so (0-axiom proved x86-64 Linux Rattle kernels)

#ifndef MFEM_RATTLE_H
#define MFEM_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Track 1: 3D PA Mass Apply (D1D=4, Q1D=4, ACCUMULATE=true, column-major)
// Matches SmemPAMassApply3D_Element<4,4,2,true>.
// Precondition: b_len >= 16, d_len == x_len == y_len, ne * 64 <= x_len, non-aliasing.
// ============================================================================
void mfem_rattle_pa_mass_3d_q4_base(const double* b_ptr, size_t b_len,
                                    const double* d_ptr, size_t d_len,
                                    const double* x_ptr, size_t x_len,
                                    double* y_ptr, size_t y_len,
                                    size_t ne);

void mfem_rattle_pa_mass_3d_q4_opt(const double* b_ptr, size_t b_len,
                                   const double* d_ptr, size_t d_len,
                                   const double* x_ptr, size_t x_len,
                                   double* y_ptr, size_t y_len,
                                   size_t ne);

// ============================================================================
// Track 2: 3D PA Diffusion Apply (D1D=4, Q1D=4, symmetric=true, ACCUMULATE=true)
// Matches SmemPADiffusionApply3D<4,4>.
// Precondition: b_len >= 16, g_len >= 16, x_len == y_len, ne * 64 <= x_len,
//               ne * 384 <= d_len (6 symmetric entries per quad pt), non-aliasing.
// ============================================================================
void mfem_rattle_pa_diffusion_3d_q4_base(const double* b_ptr, size_t b_len,
                                         const double* g_ptr, size_t g_len,
                                         const double* d_ptr, size_t d_len,
                                         const double* x_ptr, size_t x_len,
                                         double* y_ptr, size_t y_len,
                                         size_t ne);

void mfem_rattle_pa_diffusion_3d_q4_opt(const double* b_ptr, size_t b_len,
                                        const double* g_ptr, size_t g_len,
                                        const double* d_ptr, size_t d_len,
                                        const double* x_ptr, size_t x_len,
                                        double* y_ptr, size_t y_len,
                                        size_t ne);

// ============================================================================
// Track 3: Vector axpy (y[i] += alpha * x[i]) and dot (sum x[i] * y[i])
// Precondition: x_len == y_len, non-aliasing output for axpy.
// ============================================================================
void mfem_rattle_vec_axpy_f64_base(double alpha,
                                   const double* x_ptr, size_t x_len,
                                   double* y_ptr, size_t y_len);

void mfem_rattle_vec_axpy_f64_opt(double alpha,
                                  const double* x_ptr, size_t x_len,
                                  double* y_ptr, size_t y_len);

double mfem_rattle_vec_dot_f64_base(const double* x_ptr, size_t x_len,
                                    const double* y_ptr, size_t y_len);

double mfem_rattle_vec_dot_f64_opt(const double* x_ptr, size_t x_len,
                                   const double* y_ptr, size_t y_len);

#ifdef __cplusplus
}
#endif

#endif  // MFEM_RATTLE_H
