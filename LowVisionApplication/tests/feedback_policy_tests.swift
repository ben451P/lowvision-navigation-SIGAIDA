import Foundation
@main struct FeedbackTests {
    static func main() {
        var policy = FeedbackPolicy()
        precondition(policy.shouldAnnounce(key: "left", hazard: false, speaking: false, now: 0))
        precondition(!policy.shouldAnnounce(key: "ahead", hazard: false, speaking: true, now: 5))
        precondition(policy.shouldAnnounce(key: "ahead", hazard: false, speaking: false, now: 6))
        precondition(!policy.shouldAnnounce(key: "ahead", hazard: false, speaking: false, now: 7))
        precondition(policy.shouldAnnounce(key: "chair", hazard: true, speaking: true, now: 7))
        precondition(!policy.shouldAnnounce(key: "chair", hazard: true, speaking: true, now: 10))
        precondition(!policy.shouldAnnounce(key: "chair", hazard: true, speaking: false, now: 12))
        precondition(policy.shouldAnnounce(key: "chair", hazard: true, speaking: false, now: 15))
        precondition(policy.shouldAnnounce(key: "repeat", hazard: false, speaking: true, now: 16, force: true))
        let a = FeedbackPolicy.key("person detected ahead, about 2.1 meters away.", distance: 2.1)
        let b = FeedbackPolicy.key("person detected ahead, about 2.2 meters away.", distance: 2.2)
        precondition(a == b)
        precondition(a != FeedbackPolicy.key("person detected ahead, about 1.0 meters away.", distance: 1))
        policy.reset()
        precondition(policy.shouldAnnounce(key: "new session", hazard: false, speaking: false, now: 17))
        precondition(FeedbackPolicy.spokenText("person detected ahead, about 2.1 meters away.") == "person ahead, 2.1 meters.")
        print("Feedback policy passed: no routine interruption, hazard priority, cooldown, jitter suppression, repeat and reset.")
    }
}
