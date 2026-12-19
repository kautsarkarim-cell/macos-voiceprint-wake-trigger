import AppKit
import ApplicationServices
import Foundation

func getAttr(_ elem: AXUIElement, _ attr: String) -> AnyObject? {
    var value: CFTypeRef?
    let err = AXUIElementCopyAttributeValue(elem, attr as CFString, &value)
    if err == .success, let v = value {
        return v
    }
    return nil
}

func getStringAttr(_ elem: AXUIElement, _ attr: String) -> String {
    if let s = getAttr(elem, attr) as? String {
        return s
    }
    return ""
}

func getLabel(_ elem: AXUIElement) -> String {
    let parts = [
        getStringAttr(elem, kAXTitleAttribute as String),
        getStringAttr(elem, kAXDescriptionAttribute as String),
        getStringAttr(elem, kAXHelpAttribute as String),
        getStringAttr(elem, "AXLabel"),
    ].filter { !$0.isEmpty }
    return parts.joined(separator: " | ")
}

func getWindowSize(_ win: AXUIElement) -> CGSize {
    guard let val = getAttr(win, kAXSizeAttribute as String) else {
        return .zero
    }
    var size = CGSize.zero
    if CFGetTypeID(val) == AXValueGetTypeID() {
        AXValueGetValue(val as! AXValue, .cgSize, &size)
    }
    return size
}

func normalizeText(_ text: String) -> String {
    text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
}

func findTargetApp(appName: String) -> NSRunningApplication? {
    let needle = normalizeText(appName)
    guard !needle.isEmpty else { return nil }
    for app in NSWorkspace.shared.runningApplications {
        let name = normalizeText(app.localizedName ?? "")
        let bid = normalizeText(app.bundleIdentifier ?? "")
        if name.contains(needle) || bid.contains(needle) {
            return app
        }
    }
    return nil
}

func reopenTargetApp(appPath: String) {
    let trimmed = appPath.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, !trimmed.hasPrefix("-"), !trimmed.contains("..") else { return }
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/open")
    task.arguments = ["-a", trimmed]
    try? task.run()
    task.waitUntilExit()
}

struct ScanSnapshot {
    var realWindowCount: Int = 0
    var allControls: [(AXUIElement, String, String)] = []
    var activeButtons: [(AXUIElement, String)] = []
    var targetButtons: [(AXUIElement, String)] = []
    var chatLinks: [(AXUIElement, String)] = []
}

func scanWindow(root: AXUIElement, buttonNeedle: String, into snap: inout ScanSnapshot, maxNodes: Int = 10000) {
    var queue: [AXUIElement] = [root]
    var idx = 0

    while idx < queue.count && idx < maxNodes {
        let elem = queue[idx]
        idx += 1

        let role = getStringAttr(elem, kAXRoleAttribute as String)
        let label = getLabel(elem)
        let low = normalizeText(label)

        if role == "AXButton" || role == "AXCheckBox" || role == "AXMenuButton" {
            if !label.isEmpty {
                snap.allControls.append((elem, role, label))
            }
            if low.contains("end voice") || low.contains("stop voice") || low.contains("hang up") {
                snap.activeButtons.append((elem, label))
            } else if !buttonNeedle.isEmpty && low.contains(buttonNeedle) {
                snap.targetButtons.append((elem, label))
            }
        } else if role == "AXLink" && !label.isEmpty {
            snap.allControls.append((elem, role, label))
            snap.chatLinks.append((elem, label))
        }

        if role == "AXStaticText" || role == "AXImage" {
            continue
        }

        if let children = getAttr(elem, kAXChildrenAttribute as String) as? [AXUIElement] {
            for child in children {
                queue.append(child)
            }
        }
    }
}

func scanApp(app: NSRunningApplication, buttonNeedle: String) -> ScanSnapshot {
    let axApp = AXUIElementCreateApplication(app.processIdentifier)
    AXUIElementSetAttributeValue(axApp, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    AXUIElementSetAttributeValue(axApp, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)

    var snap = ScanSnapshot()
    guard let windows = getAttr(axApp, kAXWindowsAttribute as String) as? [AXUIElement], !windows.isEmpty else {
        return snap
    }

    for win in windows {
        let sz = getWindowSize(win)
        if sz.width > 0 && sz.height > 0 && (sz.width < 250 || sz.height < 180) {
            continue
        }
        snap.realWindowCount += 1
        scanWindow(root: win, buttonNeedle: buttonNeedle, into: &snap)
    }
    return snap
}

func findTargetLink(_ snap: ScanSnapshot, targetChat: String) -> (AXUIElement, String)? {
    let target = normalizeText(targetChat)
    guard !target.isEmpty else { return nil }
    for (elem, label) in snap.chatLinks where normalizeText(label) == target {
        return (elem, label)
    }
    for (elem, label) in snap.chatLinks where normalizeText(label).contains(target) {
        return (elem, label)
    }
    return nil
}

struct ParsedOptions {
    var inspectMode = false
    var unmuteMode = false
    var appName = "Notes"
    var appPath = ""
    var buttonMatch = "start voice"
    var targetChat = ""
}

func parseCLIArguments(_ args: [String]) -> ParsedOptions {
    var opts = ParsedOptions()
    var i = 1
    while i < args.count {
        let token = args[i]
        switch token {
        case "--inspect":
            opts.inspectMode = true
        case "--unmute":
            opts.unmuteMode = true
        case "--app-name":
            if i + 1 < args.count {
                i += 1
                opts.appName = args[i]
            }
        case "--app-path":
            if i + 1 < args.count {
                i += 1
                opts.appPath = args[i]
            }
        case "--button":
            if i + 1 < args.count {
                i += 1
                opts.buttonMatch = normalizeText(args[i])
            }
        case "--chat":
            if i + 1 < args.count {
                i += 1
                opts.targetChat = args[i].trimmingCharacters(in: .whitespacesAndNewlines)
            }
        default:
            break
        }
        i += 1
    }
    return opts
}

let opts = parseCLIArguments(CommandLine.arguments)

if !AXIsProcessTrusted() {
    print("ERR_NO_ACCESSIBILITY")
    exit(2)
}

if opts.unmuteMode {
    guard let app = findTargetApp(appName: opts.appName) else {
        print("ERR_NO_PROC")
        exit(1)
    }
    app.activate()
    usleep(180_000)
    let src = CGEventSource(stateID: .hidSystemState)
    let keyCodeM: CGKeyCode = 46
    if let down = CGEvent(keyboardEventSource: src, virtualKey: keyCodeM, keyDown: true),
       let up = CGEvent(keyboardEventSource: src, virtualKey: keyCodeM, keyDown: false) {
        down.flags = .maskAlternate
        up.flags = .maskAlternate
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
        print("TOGGLED_MUTE")
        exit(0)
    }
    print("ERR_KEY_EVENT")
    exit(1)
}

if opts.inspectMode {
    guard let app = findTargetApp(appName: opts.appName) else {
        print("ERR_NO_PROC")
        exit(1)
    }
    app.activate()
    usleep(200_000)
    let snap = scanApp(app: app, buttonNeedle: opts.buttonMatch)
    print("PROCESS: \(app.localizedName ?? "") (\(app.bundleIdentifier ?? "")) | windows=\(snap.realWindowCount) | controls=\(snap.allControls.count)")
    for (_, role, label) in snap.allControls.prefix(60) {
        print("  [\(role)] \(label)")
    }
    exit(0)
}

func attemptTrigger(app: NSRunningApplication) -> (String?, ScanSnapshot) {
    var snap = scanApp(app: app, buttonNeedle: opts.buttonMatch)
    if snap.realWindowCount == 0 {
        return (nil, snap)
    }
    if let (_, label) = snap.activeButtons.first {
        return ("ALREADY_ACTIVE:\(label)", snap)
    }
    if !opts.targetChat.isEmpty {
        guard let (linkElem, _) = findTargetLink(snap, targetChat: opts.targetChat) else {
            return (nil, snap)
        }
        _ = AXUIElementPerformAction(linkElem, kAXPressAction as CFString)
        usleep(300_000)
        snap = scanApp(app: app, buttonNeedle: opts.buttonMatch)
    }
    if let (elem, label) = snap.targetButtons.first {
        let err = AXUIElementPerformAction(elem, kAXPressAction as CFString)
        if err == .success {
            return ("CLICKED:\(label)", snap)
        }
        return ("ERR_PRESS:\(err.rawValue):\(label)", snap)
    }
    return (nil, snap)
}

if let app = findTargetApp(appName: opts.appName) {
    app.activate()
    usleep(150_000)
    let (result, _) = attemptTrigger(app: app)
    if let res = result {
        print(res)
        exit(res.hasPrefix("ERR_") ? 1 : 0)
    }
}

reopenTargetApp(appPath: opts.appPath)
let deadline = Date().addingTimeInterval(6.0)
var lastSnap = ScanSnapshot()
var sawWindow = false

while Date() < deadline {
    usleep(450_000)
    guard let app = findTargetApp(appName: opts.appName) else { continue }
    app.activate()
    let (result, snap) = attemptTrigger(app: app)
    lastSnap = snap
    if snap.realWindowCount > 0 { sawWindow = true }
    if let res = result {
        print(res)
        exit(res.hasPrefix("ERR_") ? 1 : 0)
    }
}

if !sawWindow || lastSnap.allControls.count <= 3 {
    print("ERR_NO_WINDOW")
} else if !opts.targetChat.isEmpty && findTargetLink(lastSnap, targetChat: opts.targetChat) == nil {
    print("CHAT_NOT_FOUND:\(opts.targetChat)")
} else {
    print("NOT_FOUND:\(lastSnap.allControls.count)")
}
exit(0)
