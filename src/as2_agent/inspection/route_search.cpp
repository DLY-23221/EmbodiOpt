// Only immutable lower bounds survive a scan. Search with the current costs,
// then resolve ties from the goal like the existing reverse Dijkstra solver.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace {
struct Node {
    double estimate, cost;
    int32_t id;
    bool operator<(const Node& other) const {
        if (estimate != other.estimate) return estimate > other.estimate;
        return id < other.id;
    }
};
}

// Returns a vertex count, zero for unreachable, or -1 for the SciPy fallback.
// Only for symmetric eight-connected grids without special doorway edges.
extern "C" int station_astar(int n, int m, int start, int goal, int single,
        const int32_t* offsets, const int32_t* dst, const int32_t* corners,
        const double* lengths, const double* lower, const double* weights,
        int32_t* path) noexcept {
    if (n <= 0 || m < 0 || start < 0 || start >= n || goal < 0 || goal >= n
            || offsets[0] != 0 || offsets[n] != m) return -1;
    if (!std::isfinite(weights[start]) || !std::isfinite(weights[goal])) return 0;
    try {
        constexpr double inf = std::numeric_limits<double>::infinity();
        std::vector<double> best(n);
        std::vector<int32_t> parent(n, -1);
        std::vector<bool> eligible(n, false);
        for (bool reverse : {false, true}) {
            const int source = reverse ? goal : start, target = reverse ? start : goal;
            std::fill(best.begin(), best.end(), inf);
            std::priority_queue<Node> queue;
            best[source] = 0.;
            queue.push({0., 0., source});
            while (!queue.empty()) {
                const Node current = queue.top();
                queue.pop();
                const int u = current.id;
                if (current.cost > best[u]) continue;
                // Include every potentially optimal chain, allowing for
                // accumulation in the opposite order on the return pass.
                if (!reverse && current.estimate > best[target] * (1. + 1e-10)) break;
                eligible[u] = true;
                if (u == target) {
                    if (!reverse) continue;
                    int count = 0;
                    for (int i = u; i >= 0; i = parent[i]) {
                        if (count >= n) return -1;
                        path[count++] = i;
                    }
                    return count;
                }
                if (offsets[u] < 0 || offsets[u+1] < offsets[u] || offsets[u+1] > m) return -1;
                for (int k = offsets[u]; k < offsets[u+1]; ++k) {
                    const int v = dst[k], a = corners[2LL*k], b = corners[2LL*k+1];
                    if (v < 0 || v >= n || a < 0 || a >= n || b < 0 || b >= n) return -1;
                    if (reverse && !eligible[v]) continue;
                    if (!std::isfinite(weights[a]) || !std::isfinite(weights[b])) continue;
                    // Match NumPy's original endpoint addition before multiplying
                    // by the double-precision edge length.
                    double sum = weights[u] + weights[v];
                    if (single) sum = static_cast<float>(sum);
                    const double cost = current.cost + .5 * lengths[k] * sum;
                    if (cost < best[v]) {
                        best[v] = cost;
                        if (reverse) parent[v] = u;
                        queue.push({reverse ? cost : cost + lower[v], cost, v});
                    }
                }
            }
            if (!reverse && !std::isfinite(best[target])) return 0;
        }
    } catch (...) {
        return -1;
    }
    return -1;
}
