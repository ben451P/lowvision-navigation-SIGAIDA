
#pragma once

#include <sqlite3.h>

#include <string>

#include "spatial.hpp"

struct SpatialObject
{
    std::string category;
    std::string objectType;
    std::string personalizedId;

    Point3D position;

    double confidence;
    std::string localizationMethod;
    std::string sessionId;
};

sqlite3_int64 InsertObject(
    sqlite3 *db,
    const SpatialObject &object);

void UpdateObjectPosition(
    sqlite3 *db,
    sqlite3_int64 objectId,
    const Point3D &position);

void PrintObjects(sqlite3 *db);
