
#pragma once

#include <vector>

struct Point3D
{
    double x;
    double y;
    double z;
};

struct CameraIntrinsics
{
    double fx; // Horizontal focal length
    double fy; // Vertical focal length
    double cx; // Horizontal principal point
    double cy; // Vertical principal point
};

Point3D BackProject(
    double u,
    double v,
    double depth,
    const CameraIntrinsics &intrinsics);

Point3D CameraToWorld(
    const Point3D &point,
    const std::vector<std::vector<double>> &transform);
