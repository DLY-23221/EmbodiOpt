// Same four separating axes and arithmetic order as footprint50.py.
// Margins, the source grid size and all actual poses come from Python.
#include <algorithm>
#include <cmath>
#include <cstddef>

#pragma STDC FP_CONTRACT OFF
extern "C" double swept_cells(const double* poses, std::size_t count,
                              const double* cells, std::size_t n,
                              double length, double radius, double half, int width) {
    double limit = half;
    for (std::size_t i = 0; i < count; ++i) {
        const double* p = poses + 9 * i;
        const double c = p[2], s = p[3], ac = std::abs(c), as = std::abs(s);
        const double along = length + p[4] + p[5];
        const double across = half + p[4] + p[6];
        const double xmax = length * ac + half * as + radius + p[7];
        const double ymax = length * as + half * ac + radius + p[8];
        for (std::size_t j = 0; j < n; ++j) {
            const double x = cells[2*j] - p[0], y = cells[2*j+1] - p[1];
            if (std::abs(c*x + s*y) > along) continue;
            const double lateral = std::abs(c*y - s*x);
            if (!width) {
                if (lateral <= across && std::abs(x) <= xmax && std::abs(y) <= ymax)
                    return 1.;
            } else {
                const double gx = (std::abs(x)-length*ac-radius-p[7]) / std::max(as, 1.e-15);
                const double gy = (std::abs(y)-length*as-radius-p[8]) / std::max(ac, 1.e-15);
                limit = std::min(limit, std::max(lateral-p[4]-p[6], std::max(gx, gy)));
            }
        }
    }
    return width ? limit : 0.;
}
