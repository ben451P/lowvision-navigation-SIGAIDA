#include "MobilePipeline.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
using namespace navigator;
int main(int argc, char **argv) {
    assert(argc == 2);
    std::ifstream in(argv[1]);
    std::string schema((std::istreambuf_iterator<char>(in)), {});
    MobilePipeline pipeline(schema);
    Frame f;
    f.sessionID = "test";
    f.timestamp = 1;
    f.trackingNormal = true;
    f.y.width = 640;
    f.y.height = 480;
    f.intrinsics = {500, 0, 0, 0, 500, 0, 320, 240, 1};
    f.cameraToWorld = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1};
    std::vector<std::string> classes{"person", "chair", "water bottle", "table"};
    std::vector<Observation> target{{"person", .9, 180, 200, 300, 440}};
    auto process = [&](const std::vector<Observation> &objects, int selected = -2,
                       std::string personal = "") {
        f.timestamp += 1;
        return pipeline.process(f, objects, classes, "person", selected, personal);
    };
    auto result = process(target);
    assert(result.status == Status::found && result.distanceMeters == -1);
    assert(result.message.find("ahead") != std::string::npos);
    // Padded 8x6 depth planes test stride handling, clockwise reversal and meters.
    float depth[6][10];
    std::uint8_t confidence[6][12]{};
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 8; ++x) {
            depth[y][x] = 3;
            confidence[y][x] = 2;
        }
    f.depth = {depth, 8, 6, sizeof(depth[0])};
    f.confidence = {confidence, 8, 6, sizeof(confidence[0])};
    result = process(target);
    assert(std::abs(result.distanceMeters - 3) < 1e-6);
    // An off-center portrait box must sample the bottom-left of native depth.
    for (int yy = 0; yy < 6; ++yy)
        for (int xx = 0; xx < 8; ++xx)
            depth[yy][xx] = yy >= 4 && xx <= 2 ? 2.f : 5.f;
    result = process({{"person", .9, 0, 0, 120, 200}});
    assert(result.message.find("left") != std::string::npos);
    assert(std::abs(result.distanceMeters - std::sqrt(.88 * .88 + .72 * .72 + 4)) < 1e-6);
    for (auto &row : confidence)
        for (auto &c : row)
            c = 0;
    confidence[4][0] = confidence[4][1] = 2;
    result = process({{"person", .9, 0, 0, 120, 200}});
    assert(result.distanceMeters == -1); // Fewer than three trustworthy samples.
    for (int yy = 0; yy < 6; ++yy)
        for (int xx = 0; xx < 8; ++xx) {
            depth[yy][xx] = 3;
            confidence[yy][xx] = 2;
        }
    result = process(target);
    result = process({});
    assert(result.status == Status::searching && result.targetWorld.empty());
    assert(result.message.find("was seen") == std::string::npos);
    assert(pipeline.locations().empty());
    result = process(target, -1, "my person");
    assert(result.status == Status::searching);
    result = process(target, 0, "my person");
    assert(result.status == Status::found);
    result = process({}, -1, "other person");
    assert(result.message.find("was seen") == std::string::npos);
    for (auto &row : depth)
        for (float &z : row)
            z = .8f;
    auto hazard = target;
    hazard.push_back({"chair", .9, 160, 200, 340, 600});
    result = process(hazard);
    assert(result.status == Status::found); // Stationary: no warning.
    f.cameraToWorld[14] -= .3f;
    result = process(hazard);
    assert(result.status == Status::hazard); // Walking toward measured obstacle.
    pipeline.resetMotion();
    f.cameraToWorld[14] -= .3f;
    result = process(hazard);
    assert(result.status == Status::found); // First frame after tracking recovery.
    f.cameraToWorld[14] += .3f;
    result = process(hazard);
    assert(result.status == Status::found); // Backing away.
    f.cameraToWorld[0] = f.cameraToWorld[10] = -1;
    result = process(hazard);
    assert(result.status == Status::found); // Rotation alone.
    f.cameraToWorld[0] = f.cameraToWorld[10] = 1;
    f.timestamp += 3;
    f.cameraToWorld[14] -= .3f;
    result = process(hazard);
    assert(result.status == Status::found); // Stale pose baseline.
    f.depth = {};
    f.confidence = {};
    f.cameraToWorld[14] -= .3f;
    result = process(hazard);
    assert(result.status == Status::found); // No depth: approach is unverified.
    hazard[1].x1 = 1;
    hazard[1].x2 = 100;
    result = process(hazard);
    assert(result.status == Status::found);
    f.timestamp += 31;
    result = process({});
    assert(result.message.find("was seen") == std::string::npos);
    f.sessionID = "another";
    result = process({});
    assert(result.message.find("was seen") == std::string::npos);
    result = pipeline.process(f, target, classes, "person");
    assert(result.status == Status::unavailable);
    f.trackingNormal = false;
    result = process(target);
    assert(result.status == Status::unavailable);
    f.allowImageOnly = true;
    result = process(target, 0, "my person");
    assert(result.status == Status::found && result.distanceMeters == -1);
    assert(result.targetWorld.empty() && result.doorWorld.empty());
    result = process({}, -1, "my person");
    assert(result.status == Status::searching && result.targetWorld.empty());
    f.allowImageOnly = false;
    f.trackingNormal = true;
    auto bad = target;
    bad[0].x2 = 481;
    bool threw = false;
    try {
        process(bad);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    assert(threw);
    result = pipeline.process(f, {}, classes, "keys");
    assert(result.status == Status::unavailable);
    f.timestamp += 1;
    f.depth = {depth, 8, 6, sizeof(depth[0])};
    f.confidence = {confidence, 8, 6, sizeof(confidence[0])};
    for (auto &row : depth) for (float &z : row) z = 3;
    auto doors = target;
    doors.push_back({"door", .8, 180, 200, 300, 440});
    result = pipeline.process(f, doors, classes, "person");
    assert(result.doorWorld.size() == 3 && result.targetWorld.empty());
    assert(result.doorWidth > .5 && result.doorWidth < 2.5);
    f.timestamp += 1;
    f.confidence = {};
    result = pipeline.process(f, doors, classes, "person");
    assert(result.doorWorld.empty());
    // Disk persistence, wall-clock age, pose-relative recall and coordinate-space isolation.
    const auto db = (std::filesystem::temp_directory_path() / "sigaida-spatial-test.db").string();
    std::filesystem::remove(db);
    f.cameraToWorld[14] = 4;
    f.sessionID = "saved-room";
    f.timestamp = 100;
    f.wallTime = 1700000000;
    f.depth = {depth, 8, 6, sizeof(depth[0])};
    f.confidence = {confidence, 8, 6, sizeof(confidence[0])};
    for (auto &row : depth) for (float &z : row) z = 3;
    {
        MobilePipeline persistent(schema, db);
        result = persistent.process(f, target, classes, "person", 0, "my item");
        assert(result.status == Status::found);
        assert(persistent.locations().size() == 1);
        assert(persistent.locations()[0].seen == f.wallTime);
        assert(persistent.locations()[0].personal == "my item");
        f.trackingNormal = false;
        f.allowImageOnly = true;
        ++f.timestamp;
        result = persistent.process(f, target, classes, "person", 0, "unaligned item");
        assert(result.status == Status::found && result.targetWorld.empty() && result.doorWorld.empty());
        assert(persistent.locations().size() == 1); // Never persist an unaligned observation.
        ++f.timestamp;
        result = persistent.process(f, {}, classes, "person", -1, "my item");
        assert(result.status == Status::searching && result.targetWorld.empty());
        f.trackingNormal = true;
        f.allowImageOnly = false;
    }
    {
        MobilePipeline reopened(schema, db);
        // Monotonic time resets across reboot; durable timestamps must not use it.
        f.timestamp = 1;
        f.wallTime += 3600;
        result = reopened.process(f, {}, classes, "person", -1, "my item");
        assert(result.status == Status::searching && result.distanceMeters < 0);
        assert(result.message.find("ahead") != std::string::npos);
        assert(result.message.find("60 minutes") != std::string::npos);
        f.cameraToWorld[13] += 2;
        ++f.timestamp;
        result = reopened.process(f, {}, classes, "person", -1, "my item");
        assert(result.message.find("left") != std::string::npos);
        f.cameraToWorld[13] -= 2;
        // Rotate 180 degrees: the remembered point is now behind the camera.
        f.cameraToWorld[0] = f.cameraToWorld[10] = -1;
        ++f.timestamp;
        result = reopened.process(f, {}, classes, "person", -1, "my item");
        assert(result.message.find("behind") != std::string::npos);
        f.cameraToWorld[0] = f.cameraToWorld[10] = 1;
        f.sessionID = "different-room";
        ++f.timestamp;
        result = reopened.process(f, {}, classes, "person", -1, "my item");
        assert(result.message.find("align its coordinates") != std::string::npos);
        assert(result.message.find("meters away") == std::string::npos);
        assert(result.targetWorld.empty()); // Never subtract coordinates from different origins.
        ++f.timestamp;
        result = reopened.process(f, target, classes, "person", 0, "my item");
        assert(reopened.locations().size() == 2);
        f.sessionID = "saved-room";
        ++f.timestamp;
        result = reopened.process(f, {}, classes, "person", -1, "my item");
        assert(result.message.find("Last known location") != std::string::npos);
        assert(result.targetWorld.size() == 3); // Newer unaligned record cannot mask this map.
        // No distance cutoff: recall keeps coordinates when the camera is in a distant room.
        f.cameraToWorld[12] += 20;
        ++f.timestamp;
        result = reopened.process(f, {}, classes, "person", -1, "my item");
        assert(result.targetWorld.size() == 3 && result.message.find("meters away") != std::string::npos);
        assert(result.distanceMeters < 0); // Still recalled, never a live found cue.
        f.cameraToWorld[12] -= 20;
        f.trackingNormal = false;
        ++f.timestamp;
        assert(reopened.process(f, {}, classes, "person", -1, "my item").status == Status::unavailable);
        assert(reopened.locations().size() == 2);
        f.trackingNormal = true;
        ++f.timestamp;
        reopened.process(f, target, classes, "person");
        assert(reopened.locations().size() == 2); // Generic sightings never create a row.
        ++f.timestamp;
        result = reopened.process(f, {}, classes, "person");
        assert(result.targetWorld.empty() && result.message.find("was seen") == std::string::npos);
        reopened.clear(true);
        assert(reopened.locations().empty());
        reopened.clear(false);
        assert(reopened.locations().empty());
    }
    std::filesystem::remove(db);
    // Scene description: no target, every object nearest first, personal-only memory, hazards first.
    {
        const auto sceneDb = (std::filesystem::temp_directory_path() / "sigaida-scene-test.db").string();
        std::filesystem::remove(sceneDb);
        MobilePipeline scene(schema, sceneDb);
        Frame s;
        s.sessionID = "scene-room";
        s.timestamp = 10;
        s.wallTime = 1700100000;
        s.trackingNormal = true;
        s.y.width = 640;
        s.y.height = 480;
        s.intrinsics = {500, 0, 0, 0, 500, 0, 320, 240, 1};
        s.cameraToWorld = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1};
        for (auto &row : depth) for (float &z : row) z = 3;
        for (auto &row : confidence) for (auto &c : row) c = 2;
        s.depth = {depth, 8, 6, sizeof(depth[0])};
        s.confidence = {confidence, 8, 6, sizeof(confidence[0])};
        std::vector<Observation> room{{"mug", .3, 380, 100, 470, 200},
                                      {"chair", .8, 10, 300, 120, 500},
                                      {"person", .9, 180, 200, 300, 440}};
        auto described = scene.process(s, room, classes, "");
        assert(described.status == Status::searching && described.targetWorld.empty());
        assert(described.scene.size() == 3);
        assert(described.scene[0].category == "person" && described.scene[0].direction == "ahead");
        assert(std::abs(described.scene[0].distanceMeters - 3) < 1e-6);
        assert(described.scene[1].category == "chair" && described.scene[1].direction == "left");
        assert(described.scene[1].distanceMeters > 3 && described.scene[1].world.size() == 3);
        assert(described.scene[2].category == "mug" && described.scene[2].direction == "right");
        assert(scene.locations().empty()); // Describe must not create category memory.
        // Without depth: still described, nothing measured or stored, most confident first.
        s.depth = {};
        s.confidence = {};
        s.timestamp += 3;
        s.wallTime += 3;
        described = scene.process(s, room, classes, "");
        assert(described.scene.size() == 3 && described.scene[0].category == "person");
        assert(described.scene[0].distanceMeters == -1 && described.scene[0].world.empty());
        assert(scene.locations().empty());
        // A target search still reports the whole scene and does not store generic targets.
        s.depth = {depth, 8, 6, sizeof(depth[0])};
        s.confidence = {confidence, 8, 6, sizeof(confidence[0])};
        s.timestamp += 1;
        s.wallTime += 1;
        described = scene.process(s, room, classes, "person");
        assert(described.status == Status::found && described.scene.size() == 3);
        assert(scene.locations().empty());
        // Hazards keep priority while describing.
        for (auto &row : depth) for (float &z : row) z = .8f;
        std::vector<Observation> obstacle{{"chair", .9, 160, 200, 340, 600}};
        s.timestamp += 1;
        s.wallTime += 1;
        scene.process(s, obstacle, classes, "");
        s.timestamp += 1;
        s.wallTime += 1;
        s.cameraToWorld[14] -= .3f;
        described = scene.process(s, obstacle, classes, "");
        assert(described.status == Status::hazard && described.scene.size() == 1);
        // Tracking loss reports nothing rather than a stale scene.
        s.trackingNormal = false;
        s.timestamp += 1;
        assert(scene.process(s, room, classes, "").scene.empty());
        s.allowImageOnly = true;
        ++s.timestamp;
        described = scene.process(s, room, classes, "");
        assert(described.scene.size() == 3 && described.status == Status::searching);
        for (const auto &object : described.scene)
            assert(object.distanceMeters == -1 && object.world.empty());
        assert(described.targetWorld.empty() && described.doorWorld.empty());
        assert(scene.locations().empty());
        scene.clear(true);
        assert(scene.locations().empty()); // No category locations were created.
        scene.clear(false);
        assert(scene.locations().empty());
        std::filesystem::remove(sceneDb);
    }
    std::cout << "Mobile pipeline: direction, padded depth, hazard priority, rejection, session "
                 "memory, invalid frames, scene description and personal-only memory passed.\n";
}
