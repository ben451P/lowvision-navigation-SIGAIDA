#include "spatial.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

void require(bool value) {
    if (!value) throw std::runtime_error("Spatial contract failed");
}
template <class Function> void rejects(Function function) {
    try { function(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("Invalid spatial input was accepted");
}
int main() {
    CameraIntrinsics k{800, 800, 320, 240};
    auto p = BackProject(400, 300, 2, k);
    require(std::abs(p.x - .2) < 1e-9 && std::abs(p.y + .15) < 1e-9 && p.z == -2);
    std::vector<std::vector<double>> transform{{1,0,0,1},{0,1,0,2},{0,0,1,3},{0,0,0,1}};
    auto world = CameraToWorld(p, transform);
    require(std::abs(world.x - 1.2) < 1e-9 && std::abs(world.y - 1.85) < 1e-9 && world.z == 1);
    rejects([&] { CameraToWorld(p, {}); });
    transform[1].clear();
    rejects([&] { CameraToWorld(p, transform); });
    rejects([&] { BackProject(0, 0, 0, k); });
    k.fx = 0;
    rejects([&] { BackProject(0, 0, 1, k); });
    k.fx = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { BackProject(0, 0, 1, k); });
}
