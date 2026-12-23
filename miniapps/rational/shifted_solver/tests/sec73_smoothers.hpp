#ifndef HYBRID_TEST_SEC73_SMOOTHERS_HPP
#define HYBRID_TEST_SEC73_SMOOTHERS_HPP

namespace mfem
{
class ParBilinearForm;
class Operator;
}

void CheckSec73Smoothers(const mfem::ParBilinearForm &form, const mfem::Operator &op);
void CheckSec73Cycles(mfem::ParBilinearForm &form, mfem::Operator &op,
                      const mfem::Operator &stiffness, const mfem::Operator &mass);

#endif
