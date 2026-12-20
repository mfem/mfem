#ifndef MFEM_MESHFREE_POISSON_PILOT_HPP
#define MFEM_MESHFREE_POISSON_PILOT_HPP

#include <iosfwd>

namespace mfem
{
namespace meshfree
{

/// Run the serial manufactured Dirichlet Poisson refinement study (pilot only).
int RunPoissonPilot(std::ostream &out);

}
}
#endif
