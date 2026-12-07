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
        guard case .scan(sectors: 0, seconds: 0) = step(p(0, 0), 1, 0) else { fatalError("Scan from current position") }
        for _ in 0..<40 { _ = step(p(0, 0), 1, 0) }
        guard case .scan = step(p(0, 0), 1, 0) else { fatalError("Time alone must not finish coverage") }
        coverage.reset()
        // Check eight headings without walking toward any wall.
        for i in 0..<8 {
            let angle = (Double(i) + 0.5) * .pi / 4 - .pi
            for _ in 0..<4 { _ = step(p(0, 0), cos(angle), sin(angle)) }
        }
        guard case .doorway(_, crossing: false) = step(p(0, 0), 1, 0) else { fatalError("Broad stationary sweep enables exit") }
        guard case .doorway(_, crossing: true) = step(p(1.3, 0), 1, 0) else { fatalError("Approach then cross doorway") }
        assert(step(p(2.5, 0), 1, 0) == .enteredRoom)
        guard case .scan(sectors: 0, seconds: 0) = step(p(2.5, 0), 1, 0) else { fatalError("Crossing resets scan") }
        guard case .scan(sectors: 0, seconds: 0) = step(p(0, 0), 1, 0, key: "chair") else { fatalError("New category resets scan") }
        coverage.reset()
        _ = step(p(0, 0), 1, 0)
        _ = step(p(1.7, 0), 1, 0)
        assert(step(p(2.5, 0), 1, 0) == .enteredRoom)
        var sweep = RoomSweep()
        for i in 0..<8 {
            let angle = (Double(i) + 0.5) * .pi / 4 - .pi
            sweep.observe(forwardX: cos(angle), forwardZ: sin(angle), now: Double(i) * 0.1)
        }
        assert(!sweep.complete && sweep.seconds == 0) // Quick spin is not an adequate scan.
        sweep.observe(forwardX: 1, forwardZ: 0, now: 10)
        sweep.pause()
        sweep.observe(forwardX: 1, forwardZ: 0, now: 10.5)
        assert(sweep.seconds == 0) // Do not count time while tracking/recognition is paused.
        for i in 1...20 { sweep.observe(forwardX: 0, forwardZ: 0, now: 11 + Double(i)) }
        assert(!sweep.complete) // Looking down does not cover the room.
        var proximity = WallProximity()
        let barrier = WorldMemory(walls: [roomWalls[0]])
        assert(proximity.warning(from: p(0, 0), memory: barrier, now: 0) == nil)
        assert(proximity.warning(from: p(1, 0), memory: barrier, now: 0.5) == nil)
        assert(proximity.warning(from: p(1.3, 0), memory: barrier, now: 1) != nil)
        assert(proximity.warning(from: p(1.1, 0), memory: barrier, now: 1.5) == nil) // Retreat.
        proximity.reset()
        assert(proximity.warning(from: p(1.3, 0), memory: barrier, now: 2) == nil) // Stationary at .7 m.
        assert(proximity.warning(from: p(1.7, 0), memory: barrier, now: 2.5) != nil)
        assert(proximity.warning(from: p(1.7, 0), memory: barrier, now: 3) != nil) // Very close even stationary.
        assert(proximity.warning(from: p(1.5, 0), memory: barrier, now: 3.5) == nil)
        proximity.reset()
        assert(proximity.warning(from: p(1.7, 5), memory: barrier, now: 4) == nil) // Beyond wall segment.
        print("Room sweep and wall proximity: stationary coverage, dwell, crossing resets, approach, retreat and close-range warnings passed.")
        proximity.reset()
        assert(proximity.warning(from: p(1.7, 0), memory: room, now: 5) == nil) // Stable opening.
        proximity.reset()
        assert(proximity.warning(from: p(1.7, 0.45), memory: room, now: 5) != nil) // Jamb margin.
        var unconfirmed = WorldMemory(walls: roomWalls)
        unconfirmed.observeDoor(p(2, 0), width: 1, now: 1)
        proximity.reset()
        assert(proximity.warning(from: p(1.7, 0), memory: unconfirmed, now: 5) != nil)
        var lock = SearchTargetLock()
        assert(lock.update(key: "door", space: "a", candidates: [p(2, 0)]) == p(2, 0))
        assert(lock.update(key: "door", space: "a", candidates: []) == p(2, 0))
        assert(lock.update(key: "door", space: "a", candidates: [p(5, 0)]) == p(2, 0))
        assert(lock.update(key: "door", space: "a", candidates: [p(2.1, 0)]) == p(2.1, 0))
        assert(lock.update(key: "chair", space: "a", candidates: []) == nil)
        _ = lock.update(key: "chair", space: "a", candidates: [p(3, 0)])
        assert(lock.update(key: "chair", space: "b", candidates: []) == nil)
        assert(lock.update(key: "chair", space: "b", candidates: [p(.nan, 0)]) == nil)
        print("Target locks and doorway warning exemptions passed.")
        // Restored policy: alignment cannot indefinitely disable collision detection.
        var recovery = RelocalizationRecovery()
        recovery.begin(restoring: true, now: 0)
        assert(!recovery.takeTimeout(now: 11.9))
        assert(recovery.takeTimeout(now: 12))
        assert(!recovery.takeTimeout(now: 30))
        recovery.begin(restoring: true, now: 40)
        recovery.update(normal: true, relocalizing: false, now: 45)
        assert(!recovery.takeTimeout(now: 60))
        print("World navigation: direct paths, wall blocking, automatic stable doors, crossing/return, blocked detours, frequency persistence and personal clearing passed.")
    }
}
