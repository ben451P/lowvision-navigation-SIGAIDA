
#include "spatial.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

// A camera converts 3D points into 2D pixels when it captures an image -> projection.
// We want to do the opposite: given a pixel and a depth, we want to find the 3D point in camera coordinates -> back-projection.
// A pixel alone corresponds to an entire ray extending outward from the camera, so we also need depth to select a particular point along that ray.
Point3D BackProject(
    double u,
    double v,
    double depth,
    const CameraIntrinsics &k)
{

    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(depth) || depth <= 0 ||
        !std::isfinite(k.fx) || !std::isfinite(k.fy) || k.fx <= 0 || k.fy <= 0 ||
        !std::isfinite(k.cx) || !std::isfinite(k.cy))
        throw std::invalid_argument("Invalid pixel, depth or camera intrinsics");

    double x = (u - k.cx) * depth / k.fx;
    double y = -(v - k.cy) * depth / k.fy;
    double z = -depth; // -z for forward in Arkit

    return {x, y, z}; // Return the 3D point in camera coordinates (not world coords)
}

// 4x4 transformation matrix * 3D point (x, y, z, 1) = 3D point in world coordinates (x', y', z', 1). The "1" is so that we can do a translation in addition to the rotation.
Point3D CameraToWorld(
    const Point3D &point,
    const std::vector<std::vector<double>> &transform)
{
    if (transform.size() != 4)
    {
        throw std::invalid_argument(
            "Transform must have exactly 4 rows");
    }

    for (const auto &row : transform) {
        if (row.size() != 4) throw std::invalid_argument("Transform must have exactly 4 columns");
        for (double value : row)
            if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite transform");
    }
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        throw std::invalid_argument("Nonfinite camera point");

    double x =
        transform[0][0] * point.x +
        transform[0][1] * point.y +
        transform[0][2] * point.z +
        transform[0][3];

    double y =
        transform[1][0] * point.x +
        transform[1][1] * point.y +
        transform[1][2] * point.z +
        transform[1][3];

    double z =
        transform[2][0] * point.x +
        transform[2][1] * point.y +
        transform[2][2] * point.z +
        transform[2][3];

    return {x, y, z};
}
