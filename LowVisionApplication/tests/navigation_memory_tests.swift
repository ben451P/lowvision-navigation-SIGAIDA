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
        var restored = try JSONDecoder().decode(WorldMemory.self, from: JSONEncoder().encode(memory))
        assert(restored.doors[0].stable && restored.predicted(item: "personal:bottle") == goal)
        restored.clearPersonal()
        assert(restored.predicted(item: "personal:bottle") == nil)
        assert(restored.predicted(item: "category:chair") == here && !restored.doors.isEmpty)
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
