import Foundation

// All points in a graph belong to ONE restored ARWorldMap. Never join unrelated maps.
struct MapPoint: Codable, Equatable {
    var x: Double
    var y: Double
    var z: Double
    func distance(_ p: MapPoint) -> Double { hypot(x - p.x, z - p.z) }
}
struct RoomPlace: Codable, Identifiable {
    let id: String
    var name: String
    var point: MapPoint
}
struct RouteStep: Codable {
    let point: MapPoint
    var doorway: Bool = false
}
struct RoomConnection: Codable {
    let from: String
    let to: String
    let steps: [RouteStep]
    var length: Double {
        zip(steps, steps.dropFirst()).reduce(0) { $0 + $1.0.point.distance($1.1.point) }
    }
}
struct ItemVisit: Codable {
    let item: String
    let room: String
    var count: Int
    var lastSeen: Double
}
struct HouseMemory: Codable {
    var places: [RoomPlace] = []
    var connections: [RoomConnection] = []
    var visits: [ItemVisit] = []

    func nearest(_ position: MapPoint, within limit: Double = 4) -> RoomPlace? {
        guard let place = places.min(by: { $0.point.distance(position) < $1.point.distance(position) }),
              place.point.distance(position) <= limit else { return nil }
        return place
    }
    mutating func observe(item: String, position: MapPoint, now: Double) {
        guard let room = nearest(position) else { return }
        // One observation episode per minute per item, not one vote per video frame.
        if let latest = visits.filter({ $0.item == item }).map(\.lastSeen).max(), now - latest < 60 { return }
        if let i = visits.firstIndex(where: { $0.item == item && $0.room == room.id }) {
            visits[i].count += 1
            visits[i].lastSeen = now
        } else { visits.append(ItemVisit(item: item, room: room.id, count: 1, lastSeen: now)) }
    }
    func suggestion(item: String) -> RoomPlace? {
        let ranked = visits.filter { $0.item == item }.sorted {
            $0.count == $1.count ? $0.lastSeen > $1.lastSeen : $0.count > $1.count
        }
        guard let best = ranked.first else { return nil }
        return places.first { $0.id == best.room }
    }
    // Dijkstra over measured, explicitly recorded connections, including their door waypoints.
    func route(from: String, to: String) -> [RouteStep]? {
        if from == to { return [] }
        var distances = [from: 0.0], paths = [from: [RouteStep]()], visited = Set<String>()
        while let node = distances.keys.filter({ !visited.contains($0) })
            .min(by: { distances[$0]! < distances[$1]! }) {
            if node == to { return paths[node] }
            visited.insert(node)
            for edge in connections where edge.from == node || edge.to == node {
                let next = edge.from == node ? edge.to : edge.from
                let steps = edge.from == node ? edge.steps : Array(edge.steps.reversed())
                let cost = distances[node]! + edge.length
                if cost < distances[next, default: .infinity] {
                    distances[next] = cost
                    paths[next] = paths[node]! + steps
                }
            }
        }
        return nil
    }
}
