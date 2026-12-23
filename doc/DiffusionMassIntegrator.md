# Applying diffusion and mass together

Use `mfem::DiffusionMassIntegrator` when a scalar H1 problem needs both
`diffusion * grad(u) · grad(v)` and `mass * u * v` integrated over the same
domain. The first coefficient is the isotropic diffusivity; the second is the
mass (reaction) weight. Both scalar coefficients may vary in space, and the
reaction weight may be positive, zero, or negative. For tensor diffusivity,
use `DiffusionIntegrator` with a `MatrixCoefficient` and add `MassIntegrator`
separately.

In an application that includes `mfem.hpp`, register **one** domain integrator
instead of registering `DiffusionIntegrator` and `MassIntegrator` separately.
Partial assembly requires a full-dimensional mesh of quadrilaterals in 2D or
hexahedra in 3D, with a uniform-order scalar H1 tensor basis. Given such a
`FiniteElementSpace` named `space`, this assembles `K + 4 M` for unit-weight
stiffness `K` and mass `M`:

```cpp
mfem::ConstantCoefficient diffusion(1.0), mass(4.0);
mfem::BilinearForm form(&space);
form.SetAssemblyLevel(mfem::AssemblyLevel::PARTIAL);
form.AddDomainIntegrator(new mfem::DiffusionMassIntegrator(diffusion, mass));
form.Assemble();
```

Use `ParBilinearForm` with a `ParFiniteElementSpace` in an MPI application;
registration is the same. The form owns the integrator, but not its coefficients
or quadrature rule. Keep those alive for the lifetime of the form. Reassemble
after changing either coefficient, the geometry, or the integration rule.
If you edit nodal coordinates directly, call `mesh.NodesUpdated()` after the
edit and before `form.Assemble()` to invalidate MFEM's cached geometric factors.

## Selecting a backend

Configure one MFEM `Device` at application startup, before creating the mesh,
space, or form, and keep it alive while using them. For example:

```cpp
mfem::Device device("cuda"); // or "hip", "debug", or "cpu"
```

The same form code works for each native backend. `cuda` and `hip` need an
MFEM build with the corresponding backend and a visible, compatible GPU.
`debug` runs the device path on the host with separate host and device memory;
it does not test GPU launches, thread synchronization, or performance. The
integrator does not dispatch through libCEED, OCCA, or RAJA. Leave the PA
memory type at its default to use storage appropriate to the selected backend.

On the device path, **both** the number of 1D basis functions (`D1D = p + 1`)
and the number of 1D quadrature points (`Q1D`) must be at most 14. Check `Q1D`
even when `p` fits: curved geometry or overintegration can raise it above 14.
This limit is on the integrator; other operations in a form or solver can have
their own limits.

**Quadrature.** Omitting the third argument (or passing `nullptr`) uses
`MassIntegrator::GetRule` for both terms. Partial assembly needs one common
tensor-product rule across the space, with the same 1D points in each direction
and the x coordinate varying fastest. Pass `&rule` as the third argument to
overintegrate or when different geometry orders would otherwise select different
default rules. For a like-for-like comparison, give both separate integrators
that same rule: the diffusion integrator can choose a different default. To
change quadrature later, select a different rule with `SetIntegrationRule` and
reassemble; do not edit an existing rule in place, because MFEM caches basis
maps and geometric factors by rule identity.

**What is fused?**

- **PA setup (`AssemblePA`):** On a native device, one kernel packs both the
  diffusion metric and the reaction weight using the same Jacobian at each
  quadrature point. Constant coefficients need only one value each. A scalar
  `QuadratureFunctionCoefficient` on an element `QuadratureSpace` can supply
  its values directly; use the same mesh and integration rule object, with
  consecutively indexed points. Other coefficients are evaluated on the host
  at setup, not inside the GPU kernel. Compatible nodal meshes and rules use
  MFEM's cached Jacobians; otherwise the Jacobians are sampled on the host
  before packing. Setup checks for nonpositive or nonfinite determinants and
  reads back the validation status. It need not be entirely GPU-resident.
  On the CPU, both weights are also formed together, using cached Jacobians for
  constant coefficients on compatible nodal meshes.
- **PA apply (`AddMultPA`):** Each element evaluates the field value and its
  gradient together and adds both terms to the existing output. The symmetric
  transpose uses the same action. Neither operation reevaluates coefficients.
- **PA diagonal (`AssembleDiagonalPA`):** A separate kernel on the device adds
  the diagonal of both terms to the existing element diagonal using the packed
  data; it is not an extra step performed on each apply.
- **Outside PA:** `AssembleElementMatrix` forms the diffusion and mass matrices
  separately and adds them. In multigrid, select the integrator on each PA level
  where you want it; selecting it on the fine level does not change an assembled
  coarse matrix or its solver. Right-hand-side assembly, boundary conditions,
  true-DOF transfers, and MPI communication are unchanged.

## Checking correctness

From a double-precision MFEM CMake build directory configured with
`MFEM_ENABLE_TESTING=ON`, build and run just the integrator's serial cases:

```sh
cmake --build . --target unit_tests
MFEM_DEVICE=cpu ./tests/unit/unit_tests '[DiffusionMassIntegrator]' -w NoTests
ctest -R '^diffusion_mass_pa_debug$' --output-on-failure --no-tests=error
```

These cases compare the fused action, transpose, and diagonal against separate
diffusion and mass terms using the same rule, including accumulation into
nonzero element vectors and comparisons with a fully assembled matrix on curved
quads and hexes. The native-device tests include a matched 2,197-true-DOF
comparison (`p=4` on 3³ curved hexes; `p=6` on 2³) and an analytic action and
diagonal check at `D1D = Q1D = 14`. For a hardware check, build `unit_tests` in
the matching `MFEM_USE_CUDA=ON` or `MFEM_USE_HIP=ON` build and run **one** of
these there, on that GPU:

```sh
ctest -R '^diffusion_mass_pa_cuda$' --output-on-failure --no-tests=error
ctest -R '^diffusion_mass_pa_hip$' --output-on-failure --no-tests=error
```

CTest sets `MFEM_DEVICE` for each named test. These are correctness checks,
not benchmarks. The invalid-Jacobian exception case additionally requires
`MFEM_USE_EXCEPTIONS=ON`. In an MPI build, the empty-partition case needs
**two** ranks. Run it on the CPU as follows, or use `MFEM_DEVICE=debug` to
check the same case under emulation. Use your site's launcher if it differs
from `mpiexec` and pass the setting to both ranks.

```sh
cmake --build . --target punit_tests
MFEM_DEVICE=cpu mpiexec -n 2 ./tests/unit/punit_tests '[DiffusionMassIntegrator]' -w NoTests
```

**Section 7.3 driver.** `sec73_pilot` and `sec73_pilot_mpi` construct
`mfem::Device("cpu")` and have no device-selection option (`-d` means
`--directory`). `--fused-pa` selects the combined fine/intermediate PA operator;
`--root Q-fused` selects a different operation, the load sampler. Neither switch
selects GPU execution. MFEM's process-wide `MFEM_DEVICE` environment setting
can override the constructor, but integrator tests do not establish that the
full pilot or its solver runs on a GPU.
