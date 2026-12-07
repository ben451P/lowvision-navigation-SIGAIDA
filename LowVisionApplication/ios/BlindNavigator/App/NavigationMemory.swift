import Foundation

// Geometry is local to one restored ARWorldMap, never shared between unrelated origins.
struct MapPoint: Codable, Equatable {
    var x: Double
    var y: Double
    var z: Double
    func distance(_ p: MapPoint) -> Double { hypot(x - p.x, z - p.z) }
    func offset(x dx: Double, z dz: Double) -> MapPoint { MapPoint(x: x + dx, y: y, z: z + dz) }
}
struct MappedWall: Codable, Identifiable {
    let id: String
    var a: MapPoint
    var b: MapPoint
    var seen: Double
    var length: Double { a.distance(b) }
    var normal: (x: Double, z: Double) { (-(b.z - a.z) / length, (b.x - a.x) / length) }
    func side(_ p: MapPoint) -> Double { (p.x - a.x) * normal.x + (p.z - a.z) * normal.z }
    func along(_ p: MapPoint) -> Double { ((p.x - a.x) * (b.x - a.x) + (p.z - a.z) * (b.z - a.z)) / length }
    func contains(_ p: MapPoint, tolerance: Double = 0.5) -> Bool {
        abs(side(p)) <= tolerance && along(p) >= 0 && along(p) <= length
    }
    func intersection(from p: MapPoint, to q: MapPoint) -> Double? {
        let start = side(p), end = side(q)
        guard abs(start - end) > 0.0001 else { return nil }
        let t = start / (start - end)
        guard t > 0.001, t < 0.999 else { return nil }
        let hit = p.offset(x: (q.x - p.x) * t, z: (q.z - p.z) * t)
        // Include a small margin at uncertain plane edges.
        guard along(hit) >= -0.2, along(hit) <= length + 0.2 else { return nil }
        return t
    }
}
struct MappedDoor: Codable, Identifiable {
    let id: String
    var point: MapPoint
    var wallID: String
    var width: Double
    var hits: Int
    var firstSeen: Double
    var lastSeen: Double
    var stable: Bool { hits >= 3 && lastSeen - firstSeen >= 0.6 }
}
struct ObjectPlace: Codable {
    let item: String
    var point: MapPoint
    var count: Int
    var lastSeen: Double
}
struct WorldMemory: Codable {
    var walls: [MappedWall] = []
    var doors: [MappedDoor] = []
    var observations: [ObjectPlace] = []

    mutating func updateWall(_ wall: MappedWall) {
        guard wall.length >= 0.7, wall.length.isFinite else { return }
        if let i = walls.firstIndex(where: { $0.id == wall.id }) {
            var updated = wall
            let old = walls[i]
            if (old.b.x - old.a.x) * (wall.b.x - wall.a.x) + (old.b.z - old.a.z) * (wall.b.z - wall.a.z) < 0 {
                updated.a = wall.b; updated.b = wall.a
            }
            walls[i] = updated
        } else { walls.append(wall) }
        // Bound scan storage; retain the most recently observed geometry.
        if walls.count > 512 { walls.sort { $0.seen > $1.seen }; walls.removeLast() }
    }
    mutating func observeDoor(_ point: MapPoint, width: Double, now: Double) {
        guard width >= 0.5, width <= 2.5,
              let wall = walls.filter({ $0.contains(point) }).min(by: { abs($0.side(point)) < abs($1.side(point)) }) else { return }
        // Project noisy detector depth onto the observed wall, not an invented infinite wall.
        let centered = point.offset(x: -wall.side(point) * wall.normal.x, z: -wall.side(point) * wall.normal.z)
        if let i = doors.firstIndex(where: { $0.wallID == wall.id && $0.point.distance(centered) < 0.65 }) {
            guard now - doors[i].lastSeen >= 0.2 else { return }
            doors[i].hits += 1
            doors[i].lastSeen = now
            doors[i].point = centered
            doors[i].width = width
        } else {
            doors.append(MappedDoor(id: UUID().uuidString, point: centered, wallID: wall.id,
                width: width, hits: 1, firstSeen: now, lastSeen: now))
        }
        if doors.count > 128 { doors.sort { $0.lastSeen > $1.lastSeen }; doors.removeLast() }
    }
    mutating func observe(item: String, point: MapPoint, now: Double) {
        guard item.hasPrefix("personal:") else { return }
        if let latest = observations.filter({ $0.item == item }).map(\.lastSeen).max(), now - latest < 60 { return }
        if let i = observations.firstIndex(where: { $0.item == item && $0.point.distance(point) < 0.75 && abs($0.point.y - point.y) < 1 }) {
            observations[i].count += 1
            observations[i].lastSeen = now
            observations[i].point = point
        } else { observations.append(ObjectPlace(item: item, point: point, count: 1, lastSeen: now)) }
        if observations.count > 1024 { observations.sort { $0.lastSeen > $1.lastSeen }; observations.removeLast() }
    }
    func predicted(item: String) -> MapPoint? {
        guard item.hasPrefix("personal:") else { return nil }
        return observations.filter { $0.item == item }.max {
            $0.count == $1.count ? $0.lastSeen < $1.lastSeen : $0.count < $1.count
        }?.point
    }
    func blockingWall(from: MapPoint, to: MapPoint, ignoring: String? = nil) -> MappedWall? {
        walls.filter { $0.id != ignoring }.compactMap { wall -> (MappedWall, Double)? in
            guard let t = wall.intersection(from: from, to: to) else { return nil }
            return (wall, t)
        }.min { $0.1 < $1.1 }?.0
    }
    mutating func clearPersonal() { observations.removeAll { $0.item.hasPrefix("personal:") } }
}
enum WorldGuidance: Equatable {
    case direct(MapPoint)
    case doorway(MapPoint, crossing: Bool)
    case blocked
    case nearby
}
struct WorldNavigator {
    private var doorID: String?
    private var entrySide = 1.0
    private var target: MapPoint?
    mutating func reset() { self = WorldNavigator() }
    mutating func next(from here: MapPoint, target goal: MapPoint, memory: WorldMemory) -> WorldGuidance {
        if target.map({ $0.distance(goal) > 0.5 }) ?? true { doorID = nil; target = goal }
        if memory.blockingWall(from: here, to: goal) == nil {
            doorID = nil
            return here.distance(goal) < 1 ? .nearby : .direct(goal)
        }
        if let id = doorID,
           let door = memory.doors.first(where: { $0.id == id && $0.stable }),
           let wall = memory.walls.first(where: { $0.id == door.wallID }), wall.contains(door.point) {
            if wall.side(here) * entrySide < -0.35 {
                // Actually crossed the wall plane: immediately resume direct navigation.
                doorID = nil
            } else {
                let entry = door.point.offset(x: wall.normal.x * entrySide * 0.7, z: wall.normal.z * entrySide * 0.7)
                let exit = door.point.offset(x: -wall.normal.x * entrySide * 0.8, z: -wall.normal.z * entrySide * 0.8)
                let crossing = here.distance(entry) < 0.5 || abs(wall.side(here)) < 0.65 && abs(wall.along(here) - wall.along(door.point)) < door.width / 2
                let waypoint = crossing ? exit : entry
                if memory.blockingWall(from: here, to: waypoint, ignoring: crossing ? wall.id : nil) != nil { return .blocked }
                return .doorway(waypoint, crossing: crossing)
            }
        } else { doorID = nil }
        // Check walls even for a target less than a meter away, across a partition.
        guard let wall = memory.blockingWall(from: here, to: goal) else {
            return here.distance(goal) < 1 ? .nearby : .direct(goal)
        }
        entrySide = wall.side(here) >= 0 ? 1 : -1
        let candidates = memory.doors.filter { $0.wallID == wall.id && $0.stable && wall.contains($0.point) }.compactMap { door -> (MappedDoor, MapPoint, Double)? in
            let entry = door.point.offset(x: wall.normal.x * entrySide * 0.7, z: wall.normal.z * entrySide * 0.7)
            guard memory.blockingWall(from: here, to: entry) == nil else { return nil }
            return (door, entry, here.distance(entry) + door.point.distance(goal))
        }
        guard let chosen = candidates.min(by: { $0.2 < $1.2 }) else { return .blocked }
        doorID = chosen.0.id
        return .doorway(chosen.1, crossing: false)
    }
}

// Per-search exclusions do not delete the user's persistent observations.
enum NearbyChoice: Equatable {
    case area(MapPoint, alternative: Bool)
    case notNearby
    case exhausted
    case noMemory
}
struct NearbySearch {
    private var item = ""
    private var skipped: [MapPoint] = []
    private var current: MapPoint?
    private var arrivedAt: Double?
    mutating func reset() { self = NearbySearch() }
    mutating func skipCurrent() {
        if let current { skipped.append(current) }
        current = nil
        arrivedAt = nil
    }
    mutating func next(item key: String, from here: MapPoint, observations: [ObjectPlace],
                       fallback: MapPoint?, range: Double, now: Double) -> NearbyChoice {
        if key != item { reset(); item = key }
        var ranked = observations.filter { $0.item == key }.sorted {
            $0.count == $1.count ? $0.lastSeen > $1.lastSeen : $0.count > $1.count
        }.map(\.point)
        if let fallback, !ranked.contains(where: { $0.distance(fallback) < 0.75 }) { ranked.append(fallback) }
        guard !ranked.isEmpty else { return .noMemory }
        if let current, here.distance(current) <= range, abs(here.y - current.y) < 2 {
            if here.distance(current) < 1 {
                if arrivedAt == nil { arrivedAt = now }
                if now - arrivedAt! >= 10 { skipCurrent() }
            } else { arrivedAt = nil }
        } else { current = nil; arrivedAt = nil }
        if current == nil {
            current = ranked.first { p in
                here.distance(p) <= range && abs(here.y - p.y) < 2 &&
                    !skipped.contains(where: { $0.distance(p) < 0.75 })
            }
        }
        guard let current else {
            return ranked.contains { here.distance($0) <= range && abs(here.y - $0.y) < 2 } ? .exhausted : .notNearby
        }
        return .area(current, alternative: !skipped.isEmpty || current != ranked.first)
    }
}

struct RelocalizationRecovery {
    static let timeout: Double = 12
    private var waitingSince: Double?
    private var recovered = false
    mutating func begin(restoring: Bool, now: Double) {
        recovered = false
        waitingSince = restoring ? now : nil
    }
    mutating func update(normal: Bool, relocalizing: Bool, now: Double) {
        if normal { waitingSince = nil }
        else if relocalizing && waitingSince == nil { waitingSince = now }
    }
    mutating func takeTimeout(now: Double) -> Bool {
        guard !recovered, let since = waitingSince, now - since >= Self.timeout else { return false }
        didRecover()
        return true
    }
    mutating func didRecover() { recovered = true; waitingSince = nil }
}

enum RoomSearchGuidance: Equatable {
    case survey(checked: Int, observed: Int, enclosed: Bool)
    case approachWall(MapPoint, checked: Int, observed: Int)
    case faceWall(MapPoint, checked: Int, observed: Int)
    case findDoor
    case doorway(MapPoint, crossing: Bool)
    case enteredRoom
}

// Coverage is per search, never an object-location memory. Only observed boundaries count.
struct GenericRoomSearch {
    static let wallDistance = 0.61
    private var origin: MapPoint?
    private var item = ""
    private var checked = Set<String>()
    private var facingSince: [String: Double] = [:]
    private var previousSample: Double?
    private var exitID: String?
    private var exitSide = 1.0
    private var entranceID: String?
    private var previousPosition: MapPoint?

    mutating func reset() { self = GenericRoomSearch() }
    mutating func pause() { facingSince = [:]; previousSample = nil; previousPosition = nil }
    private func nearestPoint(_ p: MapPoint, on wall: MappedWall) -> MapPoint {
        let along = min(max(wall.along(p), 0), wall.length)
        return wall.a.offset(x: (wall.b.x - wall.a.x) * along / wall.length,
                             z: (wall.b.z - wall.a.z) * along / wall.length)
    }
    private func boundary(from center: MapPoint, memory: WorldMemory) -> ([MappedWall], Bool) {
        var ids = Set<String>(), enclosed = true
        // Ray enclosure limits the room to the first visible boundary in each direction.
        for i in 0..<32 {
            let angle = Double(i) * 2 * .pi / 32
            let end = center.offset(x: cos(angle) * 15, z: sin(angle) * 15)
            let nearest = memory.walls.compactMap { wall -> (String, Double)? in
                guard wall.length > 0.7, let distance = wall.intersection(from: center, to: end) else { return nil }
                return (wall.id, distance)
            }.min { $0.1 < $1.1 }
            if let nearest { ids.insert(nearest.0) } else { enclosed = false }
        }
        return (memory.walls.filter { ids.contains($0.id) }, enclosed && ids.count >= 3)
    }
    mutating func next(item key: String, from here: MapPoint, forwardX: Double, forwardZ: Double,
                       memory: WorldMemory, now: Double) -> RoomSearchGuidance {
        if item != key { reset(); item = key }
        if origin == nil { origin = here }
        if let previousSample, now - previousSample > 1 || now <= previousSample { facingSince = [:] }
        previousSample = now
        defer { previousPosition = here }
        // The user may choose an exit before coverage is complete. Do not keep
        // directing them toward the previous room's unchecked walls after crossing.
        if let previous = previousPosition, exitID == nil {
            for door in memory.doors where door.stable {
                guard let wall = memory.walls.first(where: { $0.id == door.wallID }),
                      let t = wall.intersection(from: previous, to: here) else { continue }
                let hit = previous.offset(x: (here.x - previous.x) * t, z: (here.z - previous.z) * t)
                guard abs(wall.along(hit) - wall.along(door.point)) <= door.width / 2 else { continue }
                origin = here; checked = []; facingSince = [:]; entranceID = door.id
                return .enteredRoom
            }
        }
        if let id = exitID,
           let door = memory.doors.first(where: { $0.id == id }),
           let wall = memory.walls.first(where: { $0.id == door.wallID }),
           wall.side(here) * exitSide < -0.35 {
            // Start the next room only after actually crossing near the selected door.
            if abs(wall.along(here) - wall.along(door.point)) < max(door.width / 2, 0.65) {
                origin = here; checked = []; facingSince = [:]
                entranceID = id; exitID = nil
                return .enteredRoom
            }
            // Crossing elsewhere invalidates the old room; do not claim a doorway traversal.
            origin = here; checked = []; facingSince = [:]; exitID = nil
        }
        let (walls, enclosed) = boundary(from: origin!, memory: memory)
        let boundaryIDs = Set(walls.map(\.id))
        checked.formIntersection(boundaryIDs)
        facingSince = facingSince.filter { boundaryIDs.contains($0.key) }
        let norm = hypot(forwardX, forwardZ)
        for wall in walls where !checked.contains(wall.id) {
            let foot = nearestPoint(here, on: wall)
            let distance = here.distance(foot)
            let facing = norm > 0.35 && distance > 0.05 &&
                ((foot.x - here.x) * forwardX + (foot.z - here.z) * forwardZ) / (distance * norm) >= cos(.pi / 6)
            // About two feet, not contact with the wall; hold view for one second.
            if distance >= 0.35 && distance <= 0.8 && facing {
                if facingSince[wall.id] == nil { facingSince[wall.id] = now }
                if now - facingSince[wall.id]! >= 1 { checked.insert(wall.id) }
            } else { facingSince[wall.id] = nil }
        }
        if let wall = walls.filter({ !checked.contains($0.id) }).min(by: {
            here.distance(nearestPoint(here, on: $0)) < here.distance(nearestPoint(here, on: $1))
        }) {
            exitID = nil
            let foot = nearestPoint(here, on: wall)
            let side = wall.side(origin!) >= 0 ? 1.0 : -1.0
            let goal = foot.offset(x: side * wall.normal.x * Self.wallDistance,
                                   z: side * wall.normal.z * Self.wallDistance)
            if here.distance(foot) >= 0.35 && here.distance(foot) <= 0.8 {
                return .faceWall(foot, checked: checked.count, observed: walls.count)
            }
            if memory.blockingWall(from: here, to: goal) == nil {
                return .approachWall(goal, checked: checked.count, observed: walls.count)
            }
            return .survey(checked: checked.count, observed: walls.count, enclosed: enclosed)
        }
        guard enclosed else { return .survey(checked: checked.count, observed: walls.count, enclosed: false) }
        let doors = memory.doors.filter { door in
            door.stable && boundaryIDs.contains(door.wallID) && door.id != entranceID &&
                memory.walls.first(where: { $0.id == door.wallID })?.contains(door.point) == true
        }
        if exitID == nil || !doors.contains(where: { $0.id == exitID }) {
            exitID = doors.filter { door in
                guard let wall = walls.first(where: { $0.id == door.wallID }) else { return false }
                let side = wall.side(origin!) >= 0 ? 1.0 : -1.0
                let entry = door.point.offset(x: side * wall.normal.x * 0.7, z: side * wall.normal.z * 0.7)
                return memory.blockingWall(from: here, to: entry) == nil
            }.min { here.distance($0.point) < here.distance($1.point) }?.id
        }
        guard let door = doors.first(where: { $0.id == exitID }), let wall = walls.first(where: { $0.id == door.wallID }) else { return .findDoor }
        exitSide = wall.side(origin!) >= 0 ? 1 : -1
        let entry = door.point.offset(x: wall.normal.x * exitSide * 0.7, z: wall.normal.z * exitSide * 0.7)
        let crossing = here.distance(entry) < 0.5 || abs(wall.side(here)) < 0.65 && abs(wall.along(here) - wall.along(door.point)) < door.width / 2
        let goal = crossing ? door.point.offset(x: -wall.normal.x * exitSide * 0.8, z: -wall.normal.z * exitSide * 0.8) : entry
        guard memory.blockingWall(from: here, to: goal, ignoring: crossing ? wall.id : nil) == nil else { return .findDoor }
        return .doorway(goal, crossing: crossing)
    }
}
