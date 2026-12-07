import Foundation
@main struct NavigationTests {
    static func main() throws {
        let here = MapPoint(x: -2, y: 1, z: 0), goal = MapPoint(x: 3, y: 1, z: 0)
        var memory = WorldMemory()
        var nav = WorldNavigator()
        assert(nav.next(from: here, target: goal, memory: memory) == .direct(goal))
        let wall = MappedWall(id: "wall", a: MapPoint(x: 0, y: 0, z: -4), b: MapPoint(x: 0, y: 0, z: 4), seen: 1)
        let far = MapPoint(x: -20, y: 1, z: 0)
        assert(nav.next(from: far, target: goal, memory: memory) == .direct(goal))
        memory.updateWall(wall)
        assert(nav.next(from: here, target: goal, memory: memory) == .blocked)
        let door = MapPoint(x: 0, y: 1, z: 2)
        memory.observeDoor(door, width: 1, now: 1)
        memory.observeDoor(door, width: 1, now: 1.4)
        assert(nav.next(from: here, target: goal, memory: memory) == .blocked) // Unstable candidate.
        memory.observeDoor(door, width: 1, now: 1.8)
        assert(memory.doors.count == 1 && memory.doors[0].stable)
        memory.updateWall(MappedWall(id: "wall", a: wall.b, b: wall.a, seen: 2))
        assert(memory.walls[0].a == wall.a) // Refinement must not invert crossing sides.
        nav.reset()
        guard case .doorway = nav.next(from: far, target: goal, memory: memory) else {
            fatalError("Distant rooms must still get doorway guidance")
        }
        nav.reset()
        guard case .doorway(let entry, crossing: false) = nav.next(from: here, target: goal, memory: memory) else { fatalError("Expected detour") }
        assert(entry.x < 0 && entry.z == 2)
        guard case .doorway(let exit, crossing: true) = nav.next(from: entry, target: goal, memory: memory) else { fatalError("Expected doorway crossing") }
        assert(exit.x > 0)
        assert(nav.next(from: MapPoint(x: 0.5, y: 1, z: 2), target: goal, memory: memory) == .direct(goal))
        // Door presence without a wall never forces a detour.
        var withoutWalls = memory; withoutWalls.walls = []
        nav.reset()
        assert(nav.next(from: here, target: goal, memory: withoutWalls) == .direct(goal))
        // A partition still blocks a nearby target across it.
        nav.reset()
        assert(nav.next(from: MapPoint(x: -0.2, y: 1, z: 0), target: MapPoint(x: 0.2, y: 1, z: 0), memory: WorldMemory(walls: [wall])) == .blocked)
        // A wall between us and the door prevents an invented approach path.
        memory.updateWall(MappedWall(id: "second", a: MapPoint(x: -3, y: 0, z: 1), b: MapPoint(x: 0, y: 0, z: 1), seen: 1))
        nav.reset()
        assert(nav.next(from: here, target: goal, memory: memory) == .blocked)
        memory.observe(item: "personal:bottle", point: goal, now: 100)
        memory.observe(item: "personal:bottle", point: goal, now: 101)
        assert(memory.observations[0].count == 1)
        memory.observe(item: "personal:bottle", point: goal, now: 161)
        memory.observe(item: "personal:bottle", point: here, now: 222)
        assert(memory.predicted(item: "personal:bottle") == goal)
        memory.observe(item: "category:chair", point: here, now: 300)
        assert(!memory.observations.contains { $0.item.hasPrefix("category:") })
        let legacy = WorldMemory(observations: [ObjectPlace(item: "category:chair", point: here, count: 10, lastSeen: 300)])
        assert(legacy.predicted(item: "category:chair") == nil)
        var restored = try JSONDecoder().decode(WorldMemory.self, from: JSONEncoder().encode(memory))
        assert(restored.doors[0].stable && restored.predicted(item: "personal:bottle") == goal)
        restored.clearPersonal()
        assert(restored.predicted(item: "personal:bottle") == nil)
        assert(restored.predicted(item: "category:chair") == nil && !restored.doors.isEmpty)
        assert(WorldMemory().doors.isEmpty && WorldMemory().observations.isEmpty)
        // Nearby ranking skips the most frequent area if it is too far away.
        let origin = MapPoint(x: 0, y: 1, z: 0)
        let nearA = MapPoint(x: 3, y: 1, z: 0), nearB = MapPoint(x: -2, y: 1, z: 0)
        let areas = [ObjectPlace(item: "keys", point: far, count: 20, lastSeen: 300),
                     ObjectPlace(item: "keys", point: nearA, count: 5, lastSeen: 200),
                     ObjectPlace(item: "keys", point: nearB, count: 2, lastSeen: 100)]
        var search = NearbySearch()
        assert(search.next(item: "keys", from: origin, observations: areas, fallback: nil, range: 5, now: 0) == .area(nearA, alternative: true))
        search.skipCurrent()
        assert(search.next(item: "keys", from: origin, observations: areas, fallback: nil, range: 5, now: 1) == .area(nearB, alternative: true))
        _ = search.next(item: "keys", from: nearB, observations: areas, fallback: nil, range: 5, now: 2)
        assert(search.next(item: "keys", from: nearB, observations: areas, fallback: nil, range: 5, now: 13) == .exhausted)
        search.reset()
        assert(search.next(item: "keys", from: origin, observations: [areas[0]], fallback: nil, range: 5, now: 0) == .notNearby)
        assert(search.next(item: "other", from: origin, observations: areas, fallback: nil, range: 5, now: 1) == .noMemory)
        assert(search.next(item: "other", from: origin, observations: [], fallback: nearA, range: 5, now: 2) == .area(nearA, alternative: false))
        // Generic search uses geometry and camera orientation, never object sightings.
        func p(_ x: Double, _ z: Double) -> MapPoint { MapPoint(x: x, y: 1, z: z) }
        let roomWalls = [
            MappedWall(id: "east", a: p(2, -2), b: p(2, 2), seen: 1),
            MappedWall(id: "west", a: p(-2, -2), b: p(-2, 2), seen: 1),
            MappedWall(id: "north", a: p(-2, -2), b: p(2, -2), seen: 1),
            MappedWall(id: "south", a: p(-2, 2), b: p(2, 2), seen: 1)]
        var room = WorldMemory(walls: roomWalls)
        room.observeDoor(p(2, 0), width: 1, now: 1)
        room.observeDoor(p(2, 0), width: 1, now: 1.4)
        room.observeDoor(p(2, 0), width: 1, now: 1.8)
        var coverage = GenericRoomSearch()
        var time = 0.0
        func step(_ point: MapPoint, _ fx: Double, _ fz: Double, key: String = "backpack") -> RoomSearchGuidance {
            time += 0.5
            return coverage.next(item: key, from: point, forwardX: fx, forwardZ: fz, memory: room, now: time)
        }
        guard case .approachWall(_, checked: 0, observed: 4) = step(p(0, 0), 1, 0) else { fatalError("Start with room coverage") }
        // Distance alone, facing away, or looking down cannot check a wall.
        for _ in 0..<4 { _ = step(p(1.4, 0), -1, 0) }
        guard case .faceWall(_, checked: 0, observed: 4) = step(p(1.4, 0), 0, 0) else { fatalError("Require camera facing wall") }
        _ = step(p(1.4, 0), 1, 0)
        coverage.pause()
        guard case .faceWall(_, checked: 0, observed: 4) = step(p(1.4, 0), 1, 0) else { fatalError("Tracking pause breaks dwell") }
        for _ in 0..<2 { _ = step(p(1.4, 0), 1, 0) }
        guard case .approachWall(_, checked: 1, observed: 4) = step(p(0, 0), 1, 0) else { fatalError("One wall checked") }
        for (point, fx, fz) in [(p(-1.4, 0), -1.0, 0.0), (p(0, -1.4), 0.0, -1.0), (p(0, 1.4), 0.0, 1.0)] {
            for _ in 0..<3 { _ = step(point, fx, fz) }
        }
        guard case .doorway(_, crossing: false) = step(p(0, 0), 1, 0) else { fatalError("Exit only after all walls checked") }
        guard case .doorway(_, crossing: true) = step(p(1.3, 0), 1, 0) else { fatalError("Approach then cross doorway") }
        assert(step(p(2.5, 0), 1, 0) == .enteredRoom)
        guard case .approachWall(_, checked: 0, _) = step(p(0, 0), 1, 0, key: "chair") else { fatalError("New category resets coverage") }
        coverage.reset()
        room.walls = [roomWalls[0]]
        _ = step(p(0, 0), 1, 0)
        for _ in 0..<3 { _ = step(p(1.4, 0), 1, 0) }
        assert(step(p(1.4, 0), 1, 0) == .survey(checked: 1, observed: 1, enclosed: false))
        coverage.reset()
        room.walls = roomWalls
        _ = step(p(0, 0), 1, 0)
        _ = step(p(1.7, 0), 1, 0)
        assert(step(p(2.5, 0), 1, 0) == .enteredRoom) // User chooses exit early.
        print("Generic room search: orientation/dwell, tracking pause, enclosure, wall coverage, doorway crossing and category reset passed.")
        // Restoration has a bounded deadline; successful alignment cancels it.
        var recovery = RelocalizationRecovery()
        recovery.begin(restoring: true, now: 100)
        assert(!recovery.takeTimeout(now: 111))
        assert(recovery.takeTimeout(now: 112))
        assert(!recovery.takeTimeout(now: 200)) // Never an automatic reset loop.
        recovery.begin(restoring: true, now: 300)
        recovery.update(normal: true, relocalizing: false, now: 305)
        assert(!recovery.takeTimeout(now: 400))
        recovery.update(normal: false, relocalizing: true, now: 410)
        assert(recovery.takeTimeout(now: 422))
        recovery.begin(restoring: false, now: 500)
        assert(!recovery.takeTimeout(now: 600)) // Fresh-session initialization is not restoration.
        print("World navigation: direct paths, wall blocking, automatic stable doors, crossing/return, blocked detours, frequency persistence and personal clearing passed.")
    }
}
