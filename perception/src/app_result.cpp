#include "app_result.hpp"

#include <algorithm>
#include <cmath>

// Converts detection results into the format the frontend wants
// detections: the detected objections, target: the targe the user wants to find.
// Return: found, searching (target type supported but not found), unavailable (not support).
navigator::Result makeAppResult(const std::vector<Detection> &detections,
                                const std::string &target,
                                const std::vector<std::string> &classes) {
    const auto first = target.find_first_not_of(" \t\r\n\f\v");
    if (first == std::string::npos)
        return {navigator::Status::invalidFrame, "Enter a target object.", -1};
    auto name = target.substr(first, target.find_last_not_of(" \t\r\n\f\v") - first + 1);
    for (char &c : name)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');

    const auto match = std::find(classes.begin(), classes.end(), name);
    const auto classId = static_cast<int>(match - classes.begin());

    // Validate every record before reporting a match, including records after it.
    bool found = false;
    for (const auto &detection : detections) {
        const auto &box = detection.box;
        if (detection.classId < 0 || detection.classId >= static_cast<int>(classes.size()) ||
            !std::isfinite(detection.confidence) || detection.confidence < 0 ||
            detection.confidence > 1 || !std::isfinite(box.x) || !std::isfinite(box.y) ||
            !std::isfinite(box.width) || !std::isfinite(box.height) || box.x < 0 || box.y < 0 ||
            box.width <= 0 || box.height <= 0)
            return {navigator::Status::invalidFrame, "Invalid detection results.", -1};
        found = found || detection.classId == classId;
    }
    if (match == classes.end())
        return {navigator::Status::unavailable, "Target is not supported by the current model.",
                -1};
    if (!found)
        return {navigator::Status::searching, "Searching for " + name + ".", -1};

    name[0] = static_cast<char>(name[0] - 'a' + 'A');
    return {navigator::Status::found, name + " detected in the current image.", -1};
}
