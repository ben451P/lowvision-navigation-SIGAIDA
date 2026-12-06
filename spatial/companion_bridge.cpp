// Small C ABI for the Python companion. Exceptions never cross the ABI.
#include "database.hpp"
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;
using Statement = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;
Statement prepare(sqlite3 *db, const char *sql) {
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
    return Statement(stmt, sqlite3_finalize);
}
void text(sqlite3_stmt *s, int i, const char *value) {
    if (sqlite3_bind_text(s, i, value, -1, SQLITE_TRANSIENT) != SQLITE_OK)
        throw std::runtime_error("Could not bind spatial key");
}
void exec(sqlite3 *db, const char *sql) {
    if (sqlite3_exec(db, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
}
}
extern "C" {
const char *spatial_error() { return error.c_str(); }
void *spatial_open(const char *path, const char *schema) {
    sqlite3 *db = nullptr;
    try {
        if (sqlite3_open(path, &db) != SQLITE_OK) throw std::runtime_error("Could not open spatial database");
        exec(db, schema);
        exec(db, "CREATE TABLE IF NOT EXISTS companion_sightings (session TEXT, identity TEXT, object_id INTEGER NOT NULL, seen REAL NOT NULL, PRIMARY KEY(session,identity))");
        return db;
    } catch (const std::exception &e) {
        error = e.what();
        if (db) sqlite3_close(db);
        return nullptr;
    }
}
void spatial_close(void *handle) { if (handle) sqlite3_close(static_cast<sqlite3 *>(handle)); }
int spatial_clear(void *handle, int personalOnly) {
    auto db = static_cast<sqlite3 *>(handle);
    try {
        exec(db, "BEGIN IMMEDIATE");
        if (personalOnly) {
            exec(db, "DELETE FROM companion_sightings WHERE object_id IN "
                     "(SELECT id FROM objects WHERE object_type='PERSONALIZED');"
                     "DELETE FROM objects WHERE object_type='PERSONALIZED';");
        } else {
            exec(db, "DELETE FROM companion_sightings; DELETE FROM objects;");
        }
        exec(db, "COMMIT");
        return 0;
    } catch (const std::exception &e) {
        error = e.what();
        sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr);
        return -1;
    }
}
int spatial_project(double u, double v, double depth, const double *k,
                    const double *columnMajor, double *output) {
    try {
        std::vector<std::vector<double>> matrix(4, std::vector<double>(4));
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) matrix[r][c] = columnMajor[c * 4 + r];
        auto point = CameraToWorld(BackProject(u, v, depth, {k[0], k[4], k[6], k[7]}), matrix);
        output[0] = point.x; output[1] = point.y; output[2] = point.z;
        return 0;
    } catch (const std::exception &e) { error = e.what(); return -1; }
}
// Return 1 for a sighting, 0 for no match, -1 for a database failure.
int spatial_seen(void *handle, const char *session, const char *identity, double *seen) {
    auto db = static_cast<sqlite3 *>(handle);
    try {
        auto q = prepare(db, "SELECT seen FROM companion_sightings WHERE session=? AND identity=?");
        text(q.get(), 1, session); text(q.get(), 2, identity);
        int result = sqlite3_step(q.get());
        if (result == SQLITE_DONE) return 0;
        if (result != SQLITE_ROW) throw std::runtime_error(sqlite3_errmsg(db));
        *seen = sqlite3_column_double(q.get(), 0);
        return 1;
    } catch (const std::exception &e) { error = e.what(); return -1; }
}
int spatial_remember(void *handle, const char *session, const char *identity,
                     const char *category, const char *personal, const double *point,
                     double confidence, double stamp) {
    auto db = static_cast<sqlite3 *>(handle);
    try {
        if (!std::isfinite(stamp) || !std::isfinite(confidence) || confidence < 0 || confidence > 1)
            throw std::invalid_argument("Invalid sighting timestamp or confidence");
        for (int i = 0; i < 3; ++i)
            if (!std::isfinite(point[i])) throw std::invalid_argument("Nonfinite object position");
        exec(db, "BEGIN IMMEDIATE");
        sqlite3_int64 id = 0;
        {
            auto q = prepare(db, "SELECT object_id FROM companion_sightings WHERE session=? AND identity=?");
            text(q.get(), 1, session); text(q.get(), 2, identity);
            int result = sqlite3_step(q.get());
            if (result == SQLITE_ROW) id = sqlite3_column_int64(q.get(), 0);
            else if (result != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(db));
        }
        Point3D position{point[0], point[1], point[2]};
        if (id) {
            UpdateObjectPosition(db, id, position);
            auto q = prepare(db, "UPDATE objects SET confidence=? WHERE id=?");
            sqlite3_bind_double(q.get(), 1, confidence); sqlite3_bind_int64(q.get(), 2, id);
            if (sqlite3_step(q.get()) != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(db));
        } else {
            id = InsertObject(db, {category, *personal ? "PERSONALIZED" : "GENERAL", personal,
                                   position, confidence, "DEPTH", session});
        }
        auto q = prepare(db, "INSERT OR REPLACE INTO companion_sightings VALUES (?,?,?,?)");
        text(q.get(), 1, session); text(q.get(), 2, identity);
        sqlite3_bind_int64(q.get(), 3, id); sqlite3_bind_double(q.get(), 4, stamp);
        if (sqlite3_step(q.get()) != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(db));
        exec(db, "COMMIT");
        return 0;
    } catch (const std::exception &e) {
        error = e.what(); sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr); return -1;
    }
}
}

#include "companion_bridge.hpp"
std::vector<SpatialLocation> spatial_locations(void *handle) {
    auto db = static_cast<sqlite3 *>(handle);
    auto q = prepare(db, "SELECT s.session,s.identity,o.category,COALESCE(o.personalized_id,''),"
                         "o.x,o.y,o.z,s.seen FROM companion_sightings s JOIN objects o "
                         "ON o.id=s.object_id ORDER BY s.seen DESC,s.identity");
    std::vector<SpatialLocation> out;
    int rc;
    while ((rc = sqlite3_step(q.get())) == SQLITE_ROW) {
        auto str = [&](int i) { return std::string(reinterpret_cast<const char *>(sqlite3_column_text(q.get(), i))); };
        out.push_back({str(0),str(1),str(2),str(3),sqlite3_column_double(q.get(),4),
            sqlite3_column_double(q.get(),5),sqlite3_column_double(q.get(),6),sqlite3_column_double(q.get(),7)});
    }
    if (rc != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(db));
    return out;
}
