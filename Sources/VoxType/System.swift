import AppKit
import ApplicationServices
import AVFoundation
import Carbon.HIToolbox

// MARK: - Permissions

enum Permissions {
    static var microphone: AVAuthorizationStatus { AVCaptureDevice.authorizationStatus(for: .audio) }

    static func requestMicrophone() async -> Bool {
        await withCheckedContinuation { c in
            AVCaptureDevice.requestAccess(for: .audio) { c.resume(returning: $0) }
        }
    }

    static var accessibility: Bool { AXIsProcessTrusted() }

    /// Shows the system prompt and adds the app to the Accessibility list.
    static func requestAccessibility() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        _ = AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
    }

    static func openMicrophoneSettings() {
        open("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
    }

    static func openAccessibilitySettings() {
        open("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
    }

    private static func open(_ s: String) {
        if let u = URL(string: s) { NSWorkspace.shared.open(u) }
    }
}

// MARK: - Text insertion

enum TextInserter {
    /// Puts `text` on the clipboard and, if allowed, pastes it into the frontmost app with ⌘V.
    /// Returns true when a paste was sent.
    @MainActor
    static func insert(_ text: String, autoPaste: Bool, restoreClipboard: Bool) -> Bool {
        let pb = NSPasteboard.general
        let saved = restoreClipboard ? snapshot(pb) : nil
        pb.clearContents()
        pb.setString(text, forType: .string)

        guard autoPaste, Permissions.accessibility else { return false }
        let ourChange = pb.changeCount
        postCommandV()

        if let saved, !saved.isEmpty {
            // Give the target app time to read the pasteboard before restoring.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
                guard pb.changeCount == ourChange else { return }   // someone else copied meanwhile
                pb.clearContents()
                pb.writeObjects(saved)
            }
        }
        return true
    }

    private static func snapshot(_ pb: NSPasteboard) -> [NSPasteboardItem] {
        (pb.pasteboardItems ?? []).map { item in
            let copy = NSPasteboardItem()
            for t in item.types { if let d = item.data(forType: t) { copy.setData(d, forType: t) } }
            return copy
        }
    }

    private static func postCommandV() {
        let src = CGEventSource(stateID: .combinedSessionState)
        let v = CGKeyCode(kVK_ANSI_V)
        let down = CGEvent(keyboardEventSource: src, virtualKey: v, keyDown: true)
        let up = CGEvent(keyboardEventSource: src, virtualKey: v, keyDown: false)
        down?.flags = .maskCommand      // explicit: ignore modifiers the user may still hold
        up?.flags = .maskCommand
        down?.post(tap: .cghidEventTap)
        up?.post(tap: .cghidEventTap)
    }
}

// MARK: - Sounds

enum Sounds {
    static func start() { NSSound(named: "Tink")?.play() }
    static func stop() { NSSound(named: "Pop")?.play() }
    static func error() { NSSound(named: "Basso")?.play() }
}

// MARK: - Task role (scheduling)

/// macOS gives an app started by LaunchServices the task role TASK_DEFAULT_APPLICATION; in that role the engine ran
/// ~5% slower (median +16-20 ms per dictation) than the same code in a command-line process (TASK_UNSPECIFIED).
/// While a transcription runs the app takes TASK_FOREGROUND_APPLICATION (+3-4 ms, measured with
/// Experiments/eval/bench_asr.py) and returns to its previous role afterwards.
@MainActor
enum TaskRole {
    private static var depth = 0
    private static var saved: task_role_t?

    /// The Mach task role (TASK_CATEGORY_POLICY): 0 unspecified, 1 foreground app, 2 background app, 7 default app, ...
    nonisolated static var current: Int {
        var info = task_category_policy_data_t(role: TASK_UNSPECIFIED)
        var count = mach_msg_type_number_t(1)
        var def: boolean_t = 0
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
                task_policy_get(mach_task_self_, task_policy_flavor_t(TASK_CATEGORY_POLICY), $0, &count, &def)
            }
        }
        return kr == KERN_SUCCESS ? Int(info.role.rawValue) : -1
    }

    @discardableResult
    nonisolated static func set(_ role: task_role_t) -> kern_return_t {
        var info = task_category_policy_data_t(role: role)
        return withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
                task_policy_set(mach_task_self_, task_policy_flavor_t(TASK_CATEGORY_POLICY), $0, 1)
            }
        }
    }

    /// Foreground role for the duration of `work` (nested calls share one switch).
    static func foreground<T>(_ work: () async throws -> T) async rethrows -> T {
        if depth == 0 {
            let cur = current
            if cur > 0 && cur != Int(TASK_FOREGROUND_APPLICATION.rawValue) && set(TASK_FOREGROUND_APPLICATION) == KERN_SUCCESS {
                saved = task_role_t(rawValue: Int32(cur))
            }
        }
        depth += 1
        defer {
            depth -= 1
            if depth == 0, let s = saved { set(s); saved = nil }
        }
        return try await work()
    }
}
