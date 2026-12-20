#ifndef MFEM_MESHFREE_TESTS_HPP
#define MFEM_MESHFREE_TESTS_HPP

#include <iosfwd>
#include <initializer_list>
#include <memory>
#include <string>

namespace mfem
{
class Table;

namespace meshfree
{
class PointSet;
class PointNeighborSearch;

/// Select the explicit tiled search for the active smoke device, or null on CPU.
std::shared_ptr<const PointNeighborSearch> MakeTiledTestSearch(std::shared_ptr<const PointSet> sources);

/// Build a test Table preserving the supplied layout-slot order.
Table MakeLayoutTable(std::initializer_list<std::initializer_list<int>> rows);

/** Run serial geometry, identity, layout and validation tests.
    Returns zero on success and nonzero on failure, writing a summary to out.
    Does not require MPI initialization, cloud generation or a PDE solve, and
    does not establish numerical, MPI or GPU correctness. */
int RunDataTests(std::ostream &out);
int RunFemSearchTests(std::ostream &out);

int RunCloudTests(std::ostream &out);
int RunPointSpaceTests(std::ostream &out);
int RunRbfFdTests(std::ostream &out);
int RunRbfSetupTests(std::ostream &out);

/** Exercise one invalid-input contract in a dedicated test process.
    MFEM error action is set to abort; SIGABRT exits with code 86 to avoid core
    files. Returning zero means the expected check failed to reject the input.
    An unknown case returns two. This must not run inside the normal smokes. */
int RunContractTest(const std::string &name);

}
}

#endif
