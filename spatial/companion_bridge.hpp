#pragma once
// Shared C ABI used by both the Python adapter and the native iOS pipeline.
extern "C" {
const char *spatial_error();
void *spatial_open(const char *path, const char *schema);
void spatial_close(void *handle);
int spatial_clear(void *handle, int personalOnly);
int spatial_project(double u, double v, double depth, const double *intrinsics,
                    const double *columnMajor, double *output);
int spatial_seen(void *handle, const char *session, const char *identity, double *seen);
int spatial_remember(void *handle, const char *session, const char *identity, const char *category,
                     const char *personal, const double *point, double confidence, double stamp);
}

#include <string>
#include <vector>
struct SpatialLocation {
    std::string room, identity, category, personal;
    double x, y, z, seen;
};
// Latest trustworthy position per identity and coordinate space, newest first.
std::vector<SpatialLocation> spatial_locations(void *handle);
