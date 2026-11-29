
#include "database.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

sqlite3_int64 InsertObject(
    sqlite3 *db,
    const SpatialObject &object)
{
    const char *sql = R"(
        INSERT INTO objects (
            category, object_type, personalized_id,
            x, y, z, confidence,
            localization_method, last_seen, session_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, unixepoch(), ?);
    )";

    sqlite3_stmt *stmt = nullptr;

    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        throw std::runtime_error(sqlite3_errmsg(db));
    }

    sqlite3_bind_text(stmt, 1, object.category.c_str(),
                      -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, object.objectType.c_str(),
                      -1, SQLITE_TRANSIENT);

    if (object.objectType == "GENERAL")
    {
        sqlite3_bind_null(stmt, 3);
    }
    else
    {
        sqlite3_bind_text(stmt, 3, object.personalizedId.c_str(),
                          -1, SQLITE_TRANSIENT);
    }

    sqlite3_bind_double(stmt, 4, object.position.x);
    sqlite3_bind_double(stmt, 5, object.position.y);
    sqlite3_bind_double(stmt, 6, object.position.z);
    sqlite3_bind_double(stmt, 7, object.confidence);
    sqlite3_bind_text(stmt, 8, object.localizationMethod.c_str(),
                      -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 9, object.sessionId.c_str(),
                      -1, SQLITE_TRANSIENT);

    int result = sqlite3_step(stmt);

    if (result != SQLITE_DONE)
    {
        std::string error = sqlite3_errmsg(db);
        sqlite3_finalize(stmt);
        throw std::runtime_error(error);
    }

    sqlite3_finalize(stmt);

    return sqlite3_last_insert_rowid(db);
}

void UpdateObjectPosition(
    sqlite3 *db,
    sqlite3_int64 objectId,
    const Point3D &position)
{
    const char *sql = R"(
        UPDATE objects
        SET x = ?, y = ?, z = ?,
            last_seen = unixepoch()
        WHERE id = ?;
    )";

    sqlite3_stmt *stmt = nullptr;

    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        throw std::runtime_error(sqlite3_errmsg(db));
    }

    sqlite3_bind_double(stmt, 1, position.x);
    sqlite3_bind_double(stmt, 2, position.y);
    sqlite3_bind_double(stmt, 3, position.z);
    sqlite3_bind_int64(stmt, 4, objectId);

    int result = sqlite3_step(stmt);

    if (result != SQLITE_DONE)
    {
        std::string error = sqlite3_errmsg(db);
        sqlite3_finalize(stmt);
        throw std::runtime_error(error);
    }

    sqlite3_finalize(stmt);
}

void PrintObjects(sqlite3 *db)
{
    const char *sql =
        "SELECT id, category, x, y, z "
        "FROM objects ORDER BY id;";

    sqlite3_stmt *stmt = nullptr;

    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    {
        throw std::runtime_error(sqlite3_errmsg(db));
    }

    int result;

    while ((result = sqlite3_step(stmt)) == SQLITE_ROW)
    {
        sqlite3_int64 id = sqlite3_column_int64(stmt, 0);

        std::string category =
            reinterpret_cast<const char *>(
                sqlite3_column_text(stmt, 1));

        double x = sqlite3_column_double(stmt, 2);
        double y = sqlite3_column_double(stmt, 3);
        double z = sqlite3_column_double(stmt, 4);

        std::cout << id << ": " << category
                  << " at (" << x << ", "
                  << y << ", " << z << ")\n";
    }

    if (result != SQLITE_DONE)
    {
        std::string error = sqlite3_errmsg(db);
        sqlite3_finalize(stmt);
        throw std::runtime_error(error);
    }

    sqlite3_finalize(stmt);
}
