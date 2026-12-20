#include "meshfree_tests.hpp"
#include "../common/collocation.hpp"
#include "../common/point_space.hpp"
#include "../common/point_set.hpp"
#include "../common/local_rbf.hpp"
#include <cmath>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <type_traits>

namespace mfem
{
namespace meshfree
{
namespace
{

static_assert(!std::is_constructible_v<PointSpace, std::shared_ptr<const PointSet>>);

class MeanEvaluator final : public PointBasisEvaluator
{
public:
   MeanEvaluator(std::shared_ptr<const PointSet> points,
                 const std::vector<StencilFunctional> &functionals)
      : points(std::move(points)), functionals(functionals) { }

   std::vector<PointBasisWeights> ComputeWeights(
      const PointSet &queries, const Array<int> &indices) const override
   {
      std::vector<PointBasisWeights> stencils;
      for (int index : indices) { stencils.push_back(MeanWeights(queries, index)); }
      indices.Read();
      return stencils;
   }

private:
   PointBasisWeights MeanWeights(const PointSet &queries, int index) const
   {
      PointBasisWeights stencil{};
      stencil.query = queries.Key(index);
      stencil.source_namespace = points->PointNamespace();
      const int count = points->Size();
      if (!count)
      {
         stencil.failure = "mean requires at least one source";
         return stencil;
      }
      stencil.source_indices.SetSize(count);
      stencil.weights.SetSize(count, functionals.size());
      for (int point = 0; point < count; ++point)
      {
         stencil.source_indices[point] = point;
         for (int functional_index = 0; functional_index < stencil.weights.Width(); ++functional_index)
         {
            stencil.weights(point, functional_index) =
               functionals[functional_index].Order() == 0 ? real_t(1)/count : 0;
         }
      }
      return stencil;
   }

   std::shared_ptr<const PointSet> points;
   std::vector<StencilFunctional> functionals;
};

class MeanApproximation final : public PointApproximation
{
public:
   bool IsInterpolatory() const override { return false; }

private:
   std::unique_ptr<PointBasisEvaluator> CreateEvaluator(
      std::shared_ptr<const PointSet> points,
      const std::vector<StencilFunctional> &functionals) const override
   { return std::make_unique<MeanEvaluator>(std::move(points), functionals); }
};

bool CheckSpace(const PointSpace &space, bool nodal, std::ostream &out)
{
   if (space.GetApproximation().IsInterpolatory() != nodal) { return false; }
   const auto &points = *space.Points();
   const auto coords = points.Coordinates();
   const real_t tol = std::max(real_t(1e-10),
                               16*points.Size()*std::numeric_limits<real_t>::epsilon());
   Array<std::uint64_t> ids({50, 51});
   Vector positions({coords[0], coords[1], real_t(0.125), real_t(-0.1875)});
   PointSet queries(119, 2, ids, positions);
   const std::shared_ptr<const PointBasis> basis = space.Tabulate(queries, Array<int>({1, 0}),
         {StencilFunctional::Value(), StencilFunctional::FirstDerivative(0)}, out, 1);
   if (!basis) { return false; }
   auto published = std::make_shared<PointBasis>(*basis);
   PointBasisOperator value_operator(space, published, 0);
   const PointBasis independent(std::move(*published));
   if (published->NumQueries() != 2 || independent.NumQueries() != 2) { return false; }
   Vector coefficients(points.Size()), values(2), derivatives(2);
   real_t mean = 0;
   for (int point = 0; point < points.Size(); ++point)
   {
      const real_t sample = 2 + coords[2*point] - 3*coords[2*point+1];
      coefficients[space.GetCoefficientIndex(point)] = sample;
      mean += sample/points.Size();
   }
   value_operator.Mult(coefficients, values);
   PointBasisOperator(space, basis, 1).Mult(coefficients, derivatives);
   for (int query_slot = 0; query_slot < 2; ++query_slot)
   {
      const int index = 1-query_slot;
      const real_t exact = nodal ? 2 + positions[2*index] - 3*positions[2*index+1] : mean;
      if (!(std::abs(values.HostRead()[query_slot]-exact) < tol &&
            std::abs(derivatives.HostRead()[query_slot]-(nodal ? 1 : 0)) < tol))
      { return false; }
   }
   auto evaluator = space.CreateEvaluator({StencilFunctional::Value()});
   for (int point = 0; point < points.Size(); ++point)
   {
      const auto stencil = evaluator->ComputeWeights(points, point);
      if (!stencil.Accepted()) { return false; }
      bool found = false;
      for (int entry = 0; entry < stencil.source_indices.Size(); ++entry)
      {
         const bool self = stencil.source_indices[entry] == point;
         found |= self;
         const real_t expected = nodal ? real_t(self) : real_t(1)/points.Size();
         if (!(std::abs(stencil.weights(entry, 0)-expected) < tol)) { return false; }
      }
      if (!found) { return false; }
   }
   return true;
}

PointSpace ReverseNumberedSpace(const std::shared_ptr<const PointSet> &points,
                                const std::shared_ptr<const PointApproximation> &family,
                                int vdim, std::uint64_t space_id)
{
   Array<int> coefficient_indices(points->Size()*vdim);
   for (int local = 0; local < coefficient_indices.Size(); ++local)
   { coefficient_indices[local] = coefficient_indices.Size()-1-local; }
   return PointSpace(points, family, vdim, space_id, &coefficient_indices);
}

#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
bool CheckStrongAndWeakBasis(const PointSpace &scalar, const PointSpace &space, std::ostream &out)
{
   const PointSet queries(122, 2, Array<std::uint64_t>({3, 5, 9}),
                          Vector({0.12, -0.17, -0.36, 0.25, 0.42, 0.09}));
   const Array<int> order({2, 0, 2, 1});
   const std::vector<StencilFunctional> requests = {StencilFunctional::Laplacian(),
                                                    StencilFunctional::FirstDerivative(0),
                                                    StencilFunctional::FirstDerivative(1)};
   const int vdim = space.GetVDim(), size = order.Size()*vdim;
   Vector trial(space.NumDofs()), test(space.NumDofs());
   for (int point = 0; point < space.Points()->Size(); ++point)
   {
      const real_t *site = space.Points()->Coordinates()+2*point;
      for (int component = 0; component < vdim; ++component)
      {
         const int coefficient_index = space.GetCoefficientIndex(point, component);
         trial[coefficient_index] = (1+component)*(site[0]*site[0]+3*site[1]*site[1]+site[0]*site[1]);
         test[coefficient_index] = site[0]-(2+component)*site[1];
      }
   }
   for (int batch : {1, 3, 8})
   {
      const std::shared_ptr<const PointBasis> basis = scalar.Tabulate(queries, order, requests, out, batch);
      if (!basis || basis->NumQueries() != order.Size() || basis->NumFunctionals() != 3) { return false; }
      for (int slot = 0; slot < order.Size(); ++slot)
      { if (!(basis->QueryKey(slot) == queries.Key(order[slot]))) { return false; } }
      Vector residual(space.NumDofs());
      residual = 0.0;
      real_t energy = 0;
      for (int functional_index = 0; functional_index < basis->NumFunctionals(); ++functional_index)
      {
         if (basis->Functional(functional_index).GetKind() != requests[functional_index].GetKind())
         { return false; }
         PointBasisOperator op(space, basis, functional_index);
         std::unique_ptr<SparseMatrix> full = op.Assemble();
         Vector action(size), assembled(size), dual(size);
         op.Mult(trial, action);
         full->Mult(trial, assembled);
         const real_t *evaluated = action.HostRead();
         for (int query_component = 0; query_component < size; ++query_component)
         {
            const int component = query_component%vdim;
            const real_t *site = queries.Coordinates()+2*order[query_component/vdim];
            const real_t derivative = functional_index == 0 ? 8 :
                                      functional_index == 1 ? 2*site[0]+site[1] : 6*site[1]+site[0];
            const real_t exact = (1+component)*derivative;
            if (!(std::abs(evaluated[query_component]-exact) < 1e-10 &&
                  std::abs(assembled.HostRead()[query_component]-evaluated[query_component]) < 1e-11))
            { return false; }
            const real_t measure = 0.25*(1+query_component/vdim);
            dual[query_component] = measure*evaluated[query_component];
            if (functional_index) { energy += measure*exact*(functional_index == 1 ? 1 : -(2+component)); }
         }
         Vector transpose(space.NumDofs()), reference(space.NumDofs());
         transpose = 42.0;
         op.MultTranspose(dual, transpose);
         full->MultTranspose(dual, reference);
         reference -= transpose;
         if (!(reference.Normlinf() < 1e-10)) { return false; }
         if (functional_index) { residual += transpose; }
      }
      if (!(std::abs(test*residual-energy) < 1e-10)) { return false; }
   }
   return true;
}

struct ValueDx { real_t value, dx; };
using ExactComponent = ValueDx (*)(real_t, real_t);

bool CheckDiskField(const char *name, const PointSpace &space, std::ostream &out,
                    std::initializer_list<ExactComponent> field)
{
   const auto &points = *space.Points();
   const int vdim = static_cast<int>(field.size());
   if (space.GetVDim() != vdim || space.NumDofs() != points.Size()*vdim)
   { out << name << ": wrong space dimension.\n"; return false; }

   Vector coefficients(space.NumDofs());
   int coefficient_index = coefficients.Size();
   for (int point = 0; point < points.Size(); ++point)
   {
      const auto *site = points.Coordinates() + 2*point;
      for (auto component : field)
      { coefficients[--coefficient_index] = component(site[0], site[1]).value; }
   }

   const PointSet queries(121, 2, Array<std::uint64_t>({0, 1, 2}),
                          Vector({0.125, -0.1875, -0.3125, 0.25, 0.4375, 0.0625}));
   const Array<int> order({2, 0, 1});
   auto matrices = AssembleCollocationMatrices(space, queries, order,
                   {StencilFunctional::Value(), StencilFunctional::FirstDerivative(0)},
                   out);
   if (matrices.size() != 2) { out << name << ": missing matrices.\n"; return false; }
   const int num_query_components = order.Size()*vdim;
   for (const auto &matrix : matrices)
   {
      if (matrix->Height() != num_query_components || matrix->Width() != coefficients.Size())
      { out << name << ": wrong collocation dimensions.\n"; return false; }
   }
   Vector values(num_query_components), derivatives(num_query_components);
   matrices[0]->Mult(coefficients, values);
   matrices[1]->Mult(coefficients, derivatives);
   for (int query_slot = 0; query_slot < order.Size(); ++query_slot)
   {
      const auto *site = queries.Coordinates() + 2*order[query_slot];
      for (int component = 0; component < vdim; ++component)
      {
         const auto exact = field.begin()[component](site[0], site[1]);
         const int index = query_slot*vdim + component;
         if (!(std::abs(values.HostRead()[index]-exact.value) < 1e-10 &&
               std::abs(derivatives.HostRead()[index]-exact.dx) < 1e-10))
         {
            out << name << ": wrong value or x-derivative at query " << order[query_slot]
                << ", component " << component << '\n';
            return false;
         }
      }
   }
   return true;
}
#endif

}

int RunPointSpaceTests(std::ostream &out)
{
   const auto coarse = GenerateUnitBallCloud(118, 2, 4);
   const auto mean = std::make_shared<const MeanApproximation>();
   const PointSpace empty(std::make_shared<PointSet>(117, 2,
                          Array<std::uint64_t>(), Vector()), mean);
   const PointSet query(119, 2, Array<std::uint64_t>({51}), Vector({0., 0.}));
   std::ostringstream rejection;
   if (!AssembleCollocationMatrices(empty, query, Array<int>({0}),
                                    {StencilFunctional::Value()}, rejection).empty() ||
       rejection.str() != "Rejected basis query 0 at point 119:51: "
       "mean requires at least one source\n")
   { out << "Missing mean basis rejection: " << rejection.str(); return 1; }
   const auto constant = ReverseNumberedSpace(coarse, mean, 1, 1);
   if (!CheckSpace(constant, false, out))
   { out << "Non-interpolatory space evaluation failed.\n"; return 1; }

   const PointSpace vector_space(coarse, mean, 2);
   Vector coefficients(vector_space.NumDofs()), unsupported;
   coefficients = 0.0;
   std::ostringstream direct_errors;
   if (vector_space.Evaluate(query, {StencilFunctional::Value()},
                             coefficients, unsupported, direct_errors) || unsupported.Size() ||
       direct_errors.str().find("does not support weight-free") == std::string::npos) { return 1; }
   const PointSpace copy(vector_space);
   if (&copy.GetApproximation() != mean.get() || copy.GetVDim() != 2 ||
       copy.GetCoefficientIndex(3, 1) != 7) { return 1; }

   const std::shared_ptr<const PointBasis> no_queries = copy.Tabulate(query, Array<int>(),
         {StencilFunctional::Value()}, out);
   if (!no_queries) { return 1; }
   PointBasisOperator rectangular(copy, no_queries, 0);
   Vector no_values, zero(copy.NumDofs());
   zero = 42.0;
   rectangular.MultTranspose(no_values, zero);
   if (rectangular.Height() != 0 || zero.Normlinf() != 0) { return 1; }

#if defined(MFEM_USE_LAPACK) && defined(MFEM_USE_DOUBLE)
   const auto fine = GenerateUnitBallCloud(120, 2, 8);
   const auto coarse_cubic = std::make_shared<const LocalRBFApproximation>(1.0/4);
   const auto fine_cubic = std::make_shared<const LocalRBFApproximation>(1.0/8);
   const auto pressure = ReverseNumberedSpace(coarse, coarse_cubic, 1, 2);
   const auto temperature = ReverseNumberedSpace(fine, fine_cubic, 1, 3);
   const auto velocity = ReverseNumberedSpace(coarse, coarse_cubic, 2, 4);
   const auto displacement = ReverseNumberedSpace(fine, fine_cubic, 3, 5);
   if (!CheckStrongAndWeakBasis(pressure, velocity, out))
   { out << "Strong action or weak transpose basis check failed.\n"; return 1; }
   if (temperature.NumDofs() <= pressure.NumDofs())
   { out << "The fine scalar space must have more DOFs than the coarse.\n"; return 1; }
   if (!CheckSpace(pressure, true, out))
   { out << "Interpolatory space evaluation failed.\n"; return 1; }
   if (!CheckDiskField("pressure", pressure, out, {
      [](real_t px, real_t py) { return ValueDx{1 + px - 2*py, 1}; }
   }) || !CheckDiskField("temperature", temperature, out, {
      [](real_t px, real_t py) { return ValueDx{2 - px*py + py*py, -py}; }
   }) || !CheckDiskField("velocity", velocity, out, {
      [](real_t px, real_t py) { return ValueDx{px*px + py, 2*px}; },
      [](real_t px, real_t py) { return ValueDx{3 - 2*px + py*py, -2}; }
   }) || !CheckDiskField("displacement", displacement, out, {
      [](real_t px, real_t py) { return ValueDx{px*px*px - py, 3*px*px}; },
      [](real_t px, real_t py) { return ValueDx{px*py*py + 2*py, py*py}; },
      [](real_t px, real_t py) { return ValueDx{1 + px*px*py, 2*px*py}; }
   })) { return 1; }
#endif
   out << "Point-space basis evaluation and collocation passed.\n";
   return 0;
}

}
}
