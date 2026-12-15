// Scattered (R, Z, value) data with k-nearest-neighbour inverse-distance
// weighting, for use by PlasmaProfile::SCATTERED_RZ.
//
// File format: one point per line, "R Z value", whitespace separated.
// Blank lines and lines starting with '#' are ignored.
//
// Neighbour search uses a uniform bucket grid over the bounding box of the
// points (about two points per cell on average), so each lookup only visits
// cells near the query point instead of every point.

#ifndef MFEM_SCATTERED_RZ_DATA
#define MFEM_SCATTERED_RZ_DATA

#include "mfem.hpp"
#include <vector>
#include <string>
#include <sstream>
#include <istream>
#include <algorithm>
#include <utility>
#include <cmath>

namespace mfem
{

namespace plasma
{

class ScatteredRZData
{
public:
   explicit ScatteredRZData(std::istream &in)
   {
      std::string line;
      while (std::getline(in, line))
      {
         if (line.empty() || line[0] == '#') { continue; }
         std::istringstream ss(line);
         double r, z, v;
         if (ss >> r >> z >> v)
         {
            R_.push_back(r);
            Z_.push_back(z);
            V_.push_back(v);
         }
      }
      MFEM_VERIFY(!R_.empty(),
                  "ScatteredRZData: no (R, Z, value) points were read.");
      BuildGrid();
   }

   int Size() const { return (int)R_.size(); }

   // Inverse-distance-weighted value at (r, z) from the k nearest points,
   // with weights 1/d^p.
   double Eval(double r, double z, int k, double p) const
   {
      const int n = (int)R_.size();
      k = std::max(1, std::min(k, n));

      // k nearest points found so far, sorted by squared distance
      std::vector<std::pair<double,int>> best;
      best.reserve(k + 1);

      const int ci = CellR(r);
      const int cj = CellZ(z);
      const int max_ring = std::max(nr_, nz_);

      for (int ring = 0; ring <= max_ring; ring++)
      {
         // Visit the cells whose Chebyshev distance from (ci, cj) is ring
         for (int j = cj - ring; j <= cj + ring; j++)
         {
            if (j < 0 || j >= nz_) { continue; }
            const bool edge_row = (j == cj - ring || j == cj + ring);
            const int step = edge_row ? 1 : 2 * ring;
            for (int i = ci - ring; i <= ci + ring; i += step)
            {
               if (i < 0 || i >= nr_) { continue; }
               VisitCell(i, j, r, z, k, best);
            }
         }

         // Every unvisited point is at least ring*h_ away, so stop once
         // the k-th best distance is within that bound.
         if ((int)best.size() == k)
         {
            const double bound = ring * h_;
            if (best.back().first <= bound * bound) { break; }
         }
      }

      if (best[0].first < 1e-24) { return V_[best[0].second]; }  // exact hit

      double num = 0.0, den = 0.0;
      for (int j = 0; j < (int)best.size(); j++)
      {
         const double w = 1.0 / std::pow(best[j].first, 0.5 * p);
         num += w * V_[best[j].second];
         den += w;
      }
      return num / den;
   }

   void PrintInfo(std::ostream &os = mfem::out) const
   {
      os << "Scattered RZ data: " << R_.size() << " points, R in ["
         << rmin_ << ", " << rmax_ << "], Z in ["
         << zmin_ << ", " << zmax_ << "], value in ["
         << *std::min_element(V_.begin(), V_.end()) << ", "
         << *std::max_element(V_.begin(), V_.end()) << "], search grid "
         << nr_ << " x " << nz_ << " cells" << std::endl;
   }

private:
   void BuildGrid()
   {
      const int n = (int)R_.size();
      rmin_ = *std::min_element(R_.begin(), R_.end());
      rmax_ = *std::max_element(R_.begin(), R_.end());
      zmin_ = *std::min_element(Z_.begin(), Z_.end());
      zmax_ = *std::max_element(Z_.begin(), Z_.end());

      const double dr = rmax_ - rmin_;
      const double dz = zmax_ - zmin_;
      const double area = dr * dz;
      const double extent = std::max(dr, dz);

      if (area > 0.0)
      {
         h_ = std::sqrt(2.0 * area / n);         // ~2 points per cell
      }
      else if (extent > 0.0)
      {
         h_ = 2.0 * extent / n;                  // points on a line
      }
      else
      {
         h_ = 1.0;                               // single location
      }

      nr_ = std::max(1, (int)std::floor(dr / h_) + 1);
      nz_ = std::max(1, (int)std::floor(dz / h_) + 1);

      // Bucket the point indices by cell (compressed row storage)
      std::vector<int> cell_of(n);
      cell_start_.assign(nr_ * nz_ + 1, 0);
      for (int p = 0; p < n; p++)
      {
         cell_of[p] = CellZ(Z_[p]) * nr_ + CellR(R_[p]);
         cell_start_[cell_of[p] + 1]++;
      }
      for (int c = 0; c < nr_ * nz_; c++)
      {
         cell_start_[c + 1] += cell_start_[c];
      }
      cell_pts_.resize(n);
      std::vector<int> fill(cell_start_.begin(), cell_start_.end() - 1);
      for (int p = 0; p < n; p++)
      {
         cell_pts_[fill[cell_of[p]]++] = p;
      }
   }

   int CellR(double r) const
   {
      const int i = (int)std::floor((r - rmin_) / h_);
      return std::max(0, std::min(i, nr_ - 1));
   }

   int CellZ(double z) const
   {
      const int j = (int)std::floor((z - zmin_) / h_);
      return std::max(0, std::min(j, nz_ - 1));
   }

   void VisitCell(int i, int j, double r, double z, int k,
                  std::vector<std::pair<double,int>> &best) const
   {
      const int c = j * nr_ + i;
      for (int q = cell_start_[c]; q < cell_start_[c + 1]; q++)
      {
         const int p = cell_pts_[q];
         const double dr = R_[p] - r, dz = Z_[p] - z;
         const double d2 = dr * dr + dz * dz;

         if ((int)best.size() == k && d2 >= best.back().first) { continue; }

         // Insert keeping best sorted by distance, at most k entries
         std::pair<double,int> e(d2, p);
         best.insert(std::upper_bound(best.begin(), best.end(), e), e);
         if ((int)best.size() > k) { best.pop_back(); }
      }
   }

   std::vector<double> R_, Z_, V_;

   double rmin_ = 0.0, rmax_ = 0.0, zmin_ = 0.0, zmax_ = 0.0;
   double h_ = 1.0;          // cell size
   int nr_ = 1, nz_ = 1;     // cells in R and Z
   std::vector<int> cell_start_;   // size nr_*nz_+1
   std::vector<int> cell_pts_;     // point indices grouped by cell
};

} // namespace plasma

} // namespace mfem

#endif // MFEM_SCATTERED_RZ_DATA
