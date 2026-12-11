// vxpost NAME [key=value ...]: post a distributed notification (the dev app's debug hooks, scripts/hud_test.sh)
import Foundation
let a = CommandLine.arguments
var info: [String: String] = [:]
for kv in a.dropFirst(2) { let p = kv.split(separator: "=", maxSplits: 1); if p.count == 2 { info[String(p[0])] = String(p[1]) } }
DistributedNotificationCenter.default().postNotificationName(.init(a[1]), object: nil, userInfo: info, deliverImmediately: true)
