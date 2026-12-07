#include "PersonalRecognition.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace navigator {
namespace {
using Statement = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;
Statement prepare(sqlite3 *db, const char *sql) {
    sqlite3_stmt *s = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &s, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
    return Statement(s, sqlite3_finalize);
}
void text(sqlite3_stmt *s, int i, const std::string &value) {
    if (sqlite3_bind_text(s, i, value.c_str(), -1, SQLITE_TRANSIENT) != SQLITE_OK)
        throw std::runtime_error("Could not bind personal item");
}
void exec(sqlite3 *db, const char *sql) {
    if (sqlite3_exec(db, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
}
void step(sqlite3 *db, sqlite3_stmt *s) {
    if (sqlite3_step(s) != SQLITE_DONE)
        throw std::runtime_error(sqlite3_errmsg(db));
}
// Pillow-style bilinear downsampling: widen filter for antialiasing, quantize each
// separable pass to uint8, then center crop. OpenCV resize alone has different AA.
cv::Mat resizeAxis(const cv::Mat &src, int length, bool horizontal) {
    int old = horizontal ? src.cols : src.rows;
    if (old == length)
        return src;
    cv::Mat dst(horizontal ? src.rows : length, horizontal ? length : src.cols, CV_8UC3);
    double scale = double(old) / length, support = std::max(1., scale);
    for (int i = 0; i < length; ++i) {
        double center = (i + .5) * scale;
        int begin = std::max(0, int(center - support + .5));
        int end = std::min(old, int(center + support + .5));
        std::vector<double> weights;
        double total = 0;
        for (int j = begin; j < end; ++j) {
            double w = std::max(0., 1 - std::abs((j + .5 - center) / support));
            weights.push_back(w);
            total += w;
        }
        for (int p = 0; p < (horizontal ? src.rows : src.cols); ++p) {
            cv::Vec3b value;
            for (int c = 0; c < 3; ++c) {
                double sum = 0;
                for (int j = begin; j < end; ++j)
                    sum += weights[j - begin] *
                           src.at<cv::Vec3b>(horizontal ? p : j, horizontal ? j : p)[c];
                value[c] = static_cast<unsigned char>(
                    std::clamp(int(std::floor(sum / total + .5)), 0, 255));
            }
            dst.at<cv::Vec3b>(horizontal ? p : i, horizontal ? i : p) = value;
        }
    }
    return dst;
}
} // namespace
PersonalRecognition::PersonalRecognition(Ort::Env &env, const std::string &path,
                                         const std::string &modelIdentity,
                                         const std::string &database)
    : identity(modelIdentity) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    session = Ort::Session(env, path.c_str(), options);
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
        throw std::runtime_error("Unexpected personal encoder tensor count");
    Ort::AllocatorWithDefaultOptions allocator;
    auto in = session.GetInputTypeInfo(0), out = session.GetOutputTypeInfo(0);
    auto input = in.GetTensorTypeAndShapeInfo(), output = out.GetTensorTypeAndShapeInfo();
    const auto shape = output.GetShape();
    if (std::string(session.GetInputNameAllocated(0, allocator).get()) != "images" ||
        std::string(session.GetOutputNameAllocated(0, allocator).get()) != "embedding" ||
        input.GetShape() != std::vector<int64_t>{1, 3, 256, 256} ||
        input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size() != 2 ||
        shape[0] != 1 || shape[1] <= 0 || shape[1] > 4096)
        throw std::runtime_error("Unexpected personal encoder contract");
    dimension = size_t(shape[1]);
    try {
        if (sqlite3_open(database.c_str(), &db) != SQLITE_OK)
            throw std::runtime_error("Could not open personal database");
        exec(
            db,
            "PRAGMA foreign_keys=ON; CREATE TABLE IF NOT EXISTS items(item_id INTEGER PRIMARY "
            "KEY,name TEXT UNIQUE NOT NULL,category TEXT NOT NULL,threshold REAL NOT "
            "NULL,real_size_cm REAL,created REAL NOT NULL); CREATE TABLE IF NOT EXISTS "
            "embeddings(item_id INTEGER NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,model "
            "TEXT NOT NULL,vec BLOB NOT NULL,source TEXT NOT NULL,created REAL NOT NULL);");
    } catch (...) {
        if (db)
            sqlite3_close(db);
        db = nullptr;
        throw;
    }
}
PersonalRecognition::~PersonalRecognition() {
    if (db)
        sqlite3_close(db);
}
cv::Mat PersonalRecognition::crop(const cv::Mat &image, const cv::Rect2f &box) const {
    double x1 = std::max(0., box.x - .12 * box.width), y1 = std::max(0., box.y - .12 * box.height);
    double x2 = std::min(double(image.cols), box.x + 1.12 * box.width);
    double y2 = std::min(double(image.rows), box.y + 1.12 * box.height);
    if (x2 - x1 < 8 || y2 - y1 < 8)
        return {};
    return image(cv::Rect(int(x1), int(y1), int(x2) - int(x1), int(y2) - int(y1)));
}
std::vector<float> PersonalRecognition::embed(const cv::Mat &bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::invalid_argument("Invalid personal crop");
    int w = bgr.cols <= bgr.rows ? 256 : int(256. * bgr.cols / bgr.rows);
    int h = bgr.rows <= bgr.cols ? 256 : int(256. * bgr.rows / bgr.cols);
    auto resized = resizeAxis(resizeAxis(bgr, w, true), h, false);
    int left = int(std::nearbyint((w - 256) / 2.)), top = int(std::nearbyint((h - 256) / 2.));
    std::vector<float> pixels(3 * 256 * 256);
    for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x)
            for (int c = 0; c < 3; ++c)
                pixels[c * 256 * 256 + y * 256 + x] =
                    resized.at<cv::Vec3b>(top + y, left + x)[2 - c] / 255.f;
    const std::int64_t shape[]{1, 3, 256, 256};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, pixels.data(), pixels.size(), shape, 4);
    const char *inputs[]{"images"};
    const char *outputs[]{"embedding"};
    auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
    auto info = result[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<int64_t>{1, int64_t(dimension)})
        throw std::runtime_error("Invalid personal embedding shape");
    const float *data = result[0].GetTensorData<float>();
    std::vector<float> vector(data, data + dimension);
    double norm = 0;
    for (float value : vector) {
        if (!std::isfinite(value))
            throw std::runtime_error("Invalid personal embedding");
        norm += value * value;
    }
    if (norm < 1e-12)
        throw std::runtime_error("Empty personal embedding");
    for (float &value : vector)
        value /= std::sqrt(norm);
    return vector;
}
void PersonalRecognition::clear() {
    exec(db, "BEGIN IMMEDIATE");
    try {
        exec(db, "DELETE FROM embeddings; DELETE FROM items; COMMIT;");
    } catch (...) {
        sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr);
        throw;
    }
}
std::vector<SavedItem> PersonalRecognition::items() {
    auto q = prepare(db, "SELECT i.name,i.category,COUNT(CASE WHEN e.source!='not_mine' THEN 1 END),"
                         "COUNT(CASE WHEN e.source='not_mine' THEN 1 END) FROM items i LEFT JOIN "
                         "embeddings e ON i.item_id=e.item_id AND e.model=? "
                         "GROUP BY i.item_id ORDER BY i.name");
    text(q.get(), 1, identity);
    std::vector<SavedItem> out;
    int rc;
    while ((rc = sqlite3_step(q.get())) == SQLITE_ROW)
        out.push_back({reinterpret_cast<const char *>(sqlite3_column_text(q.get(),0)),
            reinterpret_cast<const char *>(sqlite3_column_text(q.get(),1)),
            sqlite3_column_int(q.get(),2), sqlite3_column_int(q.get(),3)});
    if (rc != SQLITE_DONE)
        throw std::runtime_error(sqlite3_errmsg(db));
    return out;
}
std::string PersonalRecognition::category(const std::string &name) {
    auto q = prepare(db, "SELECT category FROM items WHERE name=?");
    text(q.get(), 1, name);
    if (sqlite3_step(q.get()) != SQLITE_ROW)
        throw std::runtime_error("No saved item called " + name + ". Save enrollment views first.");
    return reinterpret_cast<const char *>(sqlite3_column_text(q.get(), 0));
}
bool PersonalRecognition::hasEnrollment(const std::string &name) {
    auto q = prepare(db, "SELECT 1 FROM embeddings JOIN items USING(item_id) WHERE name=? AND "
                         "model=? AND source!='not_mine' LIMIT 1");
    text(q.get(), 1, name);
    text(q.get(), 2, identity);
    const int result = sqlite3_step(q.get());
    if (result != SQLITE_ROW && result != SQLITE_DONE)
        throw std::runtime_error(sqlite3_errmsg(db));
    return result == SQLITE_ROW;
}
void PersonalRecognition::requireEnrollment(const std::string &name) {
    if (!hasEnrollment(name))
        throw std::runtime_error("No views saved with this encoder. Re-enroll " + name + ".");
}
void PersonalRecognition::enroll(const std::string &name, const std::string &category,
                                 const std::vector<float> &vector, bool negative) {
    if (name.empty() || category.empty() || vector.size() != dimension ||
        std::any_of(vector.begin(), vector.end(), [](float v) { return !std::isfinite(v); }))
        throw std::invalid_argument("Invalid enrollment");
    exec(db, "BEGIN IMMEDIATE");
    try {
        if (negative) {
            auto q = prepare(db, "SELECT 1 FROM items JOIN embeddings USING(item_id) WHERE name=? "
                                 "AND model=? AND source!='not_mine'");
            text(q.get(), 1, name);
            text(q.get(), 2, identity);
            if (sqlite3_step(q.get()) != SQLITE_ROW)
                throw std::runtime_error("Enroll your item before saving a lookalike.");
        }
        auto q = prepare(db, "INSERT OR IGNORE INTO items(name,category,threshold,created) VALUES "
                             "(?,?,0.6,strftime('%s','now'))");
        text(q.get(), 1, name);
        text(q.get(), 2, category);
        step(db, q.get());
        if (this->category(name) != category)
            throw std::runtime_error("This name already has a different category.");
        q = prepare(db, "INSERT INTO embeddings SELECT item_id,?,?,?,strftime('%s','now') FROM "
                        "items WHERE name=?");
        text(q.get(), 1, identity);
        if (sqlite3_bind_blob(q.get(), 2, vector.data(), int(vector.size() * sizeof(float)),
                              SQLITE_TRANSIENT) != SQLITE_OK)
            throw std::runtime_error("Could not save personal embedding");
        text(q.get(), 3, negative ? "not_mine" : "enroll");
        text(q.get(), 4, name);
        step(db, q.get());
        // Same 30-negative cap as the team's store. Enrollment views are retained.
        q = prepare(db,
                    "DELETE FROM embeddings WHERE rowid IN (SELECT e.rowid FROM embeddings e JOIN "
                    "items i USING(item_id) WHERE i.name=? AND e.model=? AND e.source='not_mine' "
                    "ORDER BY e.created DESC,e.rowid DESC LIMIT -1 OFFSET 30)");
        text(q.get(), 1, name);
        text(q.get(), 2, identity);
        step(db, q.get());
        exec(db, "COMMIT");
    } catch (...) {
        sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr);
        throw;
    }
}
float PersonalRecognition::score(const std::string &name, const std::vector<float> &vector) {
    if (vector.size() != dimension)
        throw std::invalid_argument("Wrong embedding dimension");
    auto q = prepare(db, "SELECT vec,source,threshold FROM embeddings JOIN items USING(item_id) "
                         "WHERE name=? AND model=?");
    text(q.get(), 1, name);
    text(q.get(), 2, identity);
    float positive = -2, negative = -2, threshold = .6f;
    int status;
    while ((status = sqlite3_step(q.get())) == SQLITE_ROW) {
        if (sqlite3_column_bytes(q.get(), 0) != int(dimension * sizeof(float)))
            throw std::runtime_error("Incompatible stored embedding; re-enroll.");
        const auto *bytes = static_cast<const unsigned char *>(sqlite3_column_blob(q.get(), 0));
        float similarity = 0;
        for (size_t i = 0; i < dimension; ++i) {
            float v;
            std::memcpy(&v, bytes + i * sizeof(float), sizeof(float));
            if (!std::isfinite(v) || !std::isfinite(vector[i]))
                throw std::runtime_error("Invalid stored embedding");
            similarity += v * vector[i];
        }
        std::string source = reinterpret_cast<const char *>(sqlite3_column_text(q.get(), 1));
        auto &best = source == "not_mine" ? negative : positive;
        best = std::max(best, similarity);
        threshold = float(sqlite3_column_double(q.get(), 2));
    }
    if (status != SQLITE_DONE)
        throw std::runtime_error(sqlite3_errmsg(db));
    if (positive == -2)
        throw std::runtime_error("No views saved with this encoder. Re-enroll " + name + ".");
    return positive >= threshold && positive > negative ? positive : -1;
}
} // namespace navigator
