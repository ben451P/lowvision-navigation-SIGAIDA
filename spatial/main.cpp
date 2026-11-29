
#include <iostream>
#include <vector>
#include <sqlite3.h>
#include <stdexcept>

#include "spatial.hpp"
#include "database.hpp"

int main()
{
    // Simulated ARKit camera intrinsics (fx, fy, cx, cy)
    CameraIntrinsics intrinsics = {800, 800, 320, 240};

    // Camera-to-world transformation matrix (4x4), usually given from Arkit
    // Identity rotation + translation (1, 2, 3)
    // This tells us that the camera is positioned at (1, 2, 3) in ARKit world coordinates.
    std::vector<std::vector<double>> cameraTransform = {
        {1, 0, 0, 1},
        {0, 1, 0, 2},
        {0, 0, 1, 3},
        {0, 0, 0, 1}};

    // Simulated object detection
    // (u, v) are the pixel coordinates of the detected object in the image given by perception
    // In image coords, (0, 0) is the top-left corner and (width-1, height-1) is the bottom-right corner.
    double u = 400;
    double v = 300;
    double depth = 2.0;

    // Convert 2D pixel + depth to 3D camera coordinates
    Point3D cameraPoint = BackProject(
        u, v, depth, intrinsics);

    // Convert 3D camera coordinates to world coordinates
    Point3D worldPoint = CameraToWorld(
        cameraPoint, cameraTransform);

    std::cout << "Camera coordinates: ("
              << cameraPoint.x << ", "
              << cameraPoint.y << ", "
              << cameraPoint.z << ")\n";

    std::cout << "World coordinates: ("
              << worldPoint.x << ", "
              << worldPoint.y << ", "
              << worldPoint.z << ")\n";

    // Open the existing SQLite database
    sqlite3 *db = nullptr;

    int result = sqlite3_open_v2(
        "sigaida.db",
        &db,
        SQLITE_OPEN_READWRITE,
        nullptr);

    if (result != SQLITE_OK)
    {
        std::cerr << "Database open failed: "
                  << (db ? sqlite3_errmsg(db) : "Unknown error")
                  << "\n";

        if (db != nullptr)
        {
            sqlite3_close(db);
        }

        return 1;
    }

    try
    {
        // Create an object using the calculated world coordinates
        SpatialObject bottle = {
            "water_bottle",
            "PERSONALIZED",
            "bottle_demo_001",
            worldPoint,
            0.95,
            "DEPTH",
            "session_001"};

        // Insert the object into the database
        sqlite3_int64 objectId = InsertObject(db, bottle);

        std::cout << "\nInserted object with ID "
                  << objectId << "\n";

        // Retrieve and print all objects
        std::cout << "\nDatabase contents:\n";
        PrintObjects(db);

        // Simulate detecting the same object at a new position
        Point3D updatedPosition = {1.5, 1.8, 1.2};

        // Update the object's stored coordinates
        UpdateObjectPosition(db, objectId, updatedPosition);

        std::cout << "\nAfter updating the bottle:\n";
        PrintObjects(db);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Database error: "
                  << e.what() << "\n";

        sqlite3_close(db);
        return 1;
    }

    // Close the database connection
    sqlite3_close(db);

    return 0;
}
