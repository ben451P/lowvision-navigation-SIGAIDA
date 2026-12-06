import Foundation
@main struct NavigationTests {
    static func main() throws {
        let a = MapPoint(x: 0, y: 0, z: 0)
        let door = MapPoint(x: 0, y: 0, z: 2)
        let b = MapPoint(x: 3, y: 0, z: 2)
        let c = MapPoint(x: 4, y: 0, z: 2)
        var house = HouseMemory()
        house.places = [RoomPlace(id: "d", name: "Dining", point: a), RoomPlace(id: "k", name: "Kitchen", point: b), RoomPlace(id: "h", name: "Hall", point: c)]
        house.connections = [RoomConnection(from: "d", to: "k", steps: [RouteStep(point: a), RouteStep(point: door, doorway: true), RouteStep(point: b)]), RoomConnection(from: "k", to: "h", steps: [RouteStep(point: b), RouteStep(point: c)])]
        assert(house.connections[0].length == 5) // Walked path, not distance through a wall.
        assert(house.route(from: "d", to: "h")!.contains { $0.doorway })
        assert(house.route(from: "k", to: "d")!.first!.point == b)
        assert(house.route(from: "h", to: "d")!.last!.point == a)
        assert(house.route(from: "d", to: "missing") == nil)
        assert(house.route(from: "d", to: "d")!.isEmpty)
        house.observe(item: "personal:bottle", position: b, now: 100)
        house.observe(item: "personal:bottle", position: b, now: 101)
        assert(house.visits[0].count == 1) // No per-frame vote inflation.
        house.observe(item: "personal:bottle", position: b, now: 161)
        house.observe(item: "personal:bottle", position: a, now: 222)
        assert(house.suggestion(item: "personal:bottle")?.id == "k")
        assert(house.suggestion(item: "personal:other") == nil)
        let restored = try JSONDecoder().decode(HouseMemory.self, from: JSONEncoder().encode(house))
        assert(restored.suggestion(item: "personal:bottle")?.id == "k")
        assert(restored.route(from: "d", to: "h")!.count == 5)
        let separate = HouseMemory()
        assert(separate.route(from: "d", to: "h") == nil)
        print("Room paths, reverse/multi-hop routing, doorway retention, observation counts and persistence passed.")
    }
}
