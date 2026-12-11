import AppKit
import Carbon.HIToolbox

/// Watches one modifier key (e.g. Right Option) and reports press / release, so it can be
/// used as a push-to-talk key. Uses global + local NSEvent monitors (needs Accessibility).
///
/// If any other key is pressed while the modifier is held (e.g. Right ⌘ + C), the press is
/// treated as a normal shortcut and `onCancel` fires instead of `onUp`.
@MainActor
final class ModifierKeyMonitor {
    var onDown: (() -> Void)?
    var onUp: (() -> Void)?
    var onCancel: (() -> Void)?

    private var trigger: ModifierTrigger = .none
    private var monitors: [Any] = []
    private var isDown = false
    private var usedAsModifier = false

    func configure(_ t: ModifierTrigger) {
        guard t != trigger else { return }
        stop()
        trigger = t
        guard t != .none else { return }
        let flags = NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) { [weak self] e in
            MainActor.assumeIsolated { self?.handleFlags(e) }
        }
        let keys = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] _ in
            MainActor.assumeIsolated { self?.otherKey() }
        }
        let local = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] e in
            MainActor.assumeIsolated {
                if e.type == .flagsChanged { self?.handleFlags(e) } else { self?.otherKey() }
            }
            return e
        }
        monitors = [flags, keys, local].compactMap { $0 }
    }

    func stop() {
        monitors.forEach { NSEvent.removeMonitor($0) }
        monitors = []
        isDown = false
        trigger = .none
    }

    private var keyCode: Int {
        switch trigger {
        case .rightOption: return kVK_RightOption
        case .rightCommand: return kVK_RightCommand
        case .rightControl: return kVK_RightControl
        case .fn: return kVK_Function
        case .none: return -1
        }
    }

    private var flag: NSEvent.ModifierFlags {
        switch trigger {
        case .rightOption: return .option
        case .rightCommand: return .command
        case .rightControl: return .control
        case .fn: return .function
        case .none: return []
        }
    }

    private func handleFlags(_ e: NSEvent) {
        guard Int(e.keyCode) == keyCode else {
            // Another modifier changed while ours is held → it's a combo.
            if isDown, !e.modifierFlags.intersection([.command, .option, .control, .shift]).subtracting(flag).isEmpty {
                otherKey()
            }
            return
        }
        let down = e.modifierFlags.contains(flag)
        if down && !isDown {
            isDown = true
            usedAsModifier = false
            onDown?()
        } else if !down && isDown {
            isDown = false
            if usedAsModifier { onCancel?() } else { onUp?() }
        }
    }

    private func otherKey() {
        guard isDown, !usedAsModifier else { return }
        usedAsModifier = true
        onCancel?()
    }
}
