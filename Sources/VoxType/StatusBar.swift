import AppKit
import Combine
import KeyboardShortcuts

/// Native menu bar item. The menu is rebuilt only when it opens (menuNeedsUpdate),
/// so background state changes never close an open submenu.
@MainActor
final class StatusBarController: NSObject, NSMenuDelegate {
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let menu = NSMenu()
    private unowned let state: AppState
    private var cancellables = Set<AnyCancellable>()
    private var lastIcon = ""

    init(state: AppState) {
        self.state = state
        super.init()
        menu.delegate = self
        menu.autoenablesItems = false
        item.menu = menu
        updateIcon()
        // Only the icon follows live state; the menu content does not.
        state.$phase.removeDuplicates().sink { [weak self] _ in
            DispatchQueue.main.async { self?.updateIcon() }
        }.store(in: &cancellables)
        state.engine.$status.removeDuplicates().sink { [weak self] _ in
            DispatchQueue.main.async { self?.updateIcon() }
        }.store(in: &cancellables)
    }

    private func updateIcon() {
        let name: String
        switch state.phase {
        case .recording: name = "mic.fill"
        case .transcribing, .processing: name = "waveform"
        case .failed: name = "exclamationmark.triangle"
        default:
            if case .error = state.engine.status { name = "mic.slash" } else { name = "mic" }
        }
        guard name != lastIcon else { return }
        lastIcon = name
        let img = NSImage(systemSymbolName: name, accessibilityDescription: "VoxType")
        img?.isTemplate = true
        item.button?.image = img
    }

    // MARK: NSMenuDelegate

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        let s = state.settings

        let hk = KeyboardShortcuts.getShortcut(for: .dictate).map { "\($0)" } ?? "not set"
        menu.addItem(disabled("\(state.engine.status.label) · Shortcut \(hk)"))
        menu.addItem(.separator())

        if state.phase == .recording {
            menu.addItem(action("Stop and Send") { $0.stopAndProcess() })
            menu.addItem(action("Cancel Recording") { $0.cancel() })
        } else {
            menu.addItem(action("Start Recording (\(s.mode.label))") { $0.toggle() })
        }

        menu.addItem(submenu("Mode", OutputMode.allCases.map { m in
            choice(m.label, on: s.mode == m) { $0.settings.mode = m }
        }))
        menu.addItem(submenu("Translate To", translateTargets.map { t in
            choice(t, on: s.translateTarget == t) { $0.settings.translateTarget = t }
        }))
        menu.addItem(submenu("LLM Cleanup", Cleanup.allCases.map { c in
            choice(c.label, on: s.cleanup == c) { $0.settings.cleanup = c }
        }))
        menu.addItem(submenu("LLM Provider", LLMProvider.allCases.map { p in
            choice(p.label, on: s.llmProvider == p) { $0.settings.llmProvider = p }
        }))
        menu.addItem(submenu("Language", LanguageOption.all.map { l in
            choice(l.label, on: s.language == l.id) { $0.settings.language = l.id }
        }))
        var mics = [choice("System Default" + (AudioDevices.defaultInputName().map { " (\($0))" } ?? ""),
                           on: s.inputDeviceUID == nil) { $0.settings.inputDeviceUID = nil }]
        mics += AudioDevices.inputs().map { d in
            choice(d.name, on: s.inputDeviceUID == d.uid) { $0.settings.inputDeviceUID = d.uid }
        }
        menu.addItem(submenu("Microphone", mics))

        menu.addItem(.separator())
        var recent: [NSMenuItem] = state.history.items.prefix(10).map { h in
            let title = String(h.text.prefix(40)) + (h.text.count > 40 ? "…" : "")
            let mi = action(title) { $0.copy(h.text) }
            mi.toolTip = h.text
            return mi
        }
        if recent.isEmpty { recent = [disabled("No history yet")] }
        recent.append(.separator())
        recent.append(action("All History…") { _ in WindowManager.shared.showSettings(tab: .history) })
        let recentItem = submenu("Recent (click to copy)", recent)
        menu.addItem(recentItem)

        menu.addItem(.separator())
        menu.addItem(action("Settings…", key: ",") { _ in WindowManager.shared.showSettings() })
        menu.addItem(action("Shortcuts…") { _ in WindowManager.shared.showSettings(tab: .hotkeys) })
        menu.addItem(action("Permissions & Setup…") { _ in WindowManager.shared.showOnboarding() })
        menu.addItem(action("Quit VoxType", key: "q") { _ in NSApp.terminate(nil) })
    }

    // MARK: Builders

    private func disabled(_ title: String) -> NSMenuItem {
        let mi = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        mi.isEnabled = false
        return mi
    }

    private func action(_ title: String, key: String = "", _ run: @escaping (AppState) -> Void) -> NSMenuItem {
        let mi = ClosureMenuItem(title: title, keyEquivalent: key) { [weak self] in
            guard let self else { return }
            run(self.state)
        }
        return mi
    }

    private func choice(_ title: String, on: Bool, _ run: @escaping (AppState) -> Void) -> NSMenuItem {
        let mi = action(title, run)
        mi.state = on ? .on : .off
        return mi
    }

    private func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenuItem {
        let mi = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        let sub = NSMenu(title: title)
        sub.autoenablesItems = false
        items.forEach(sub.addItem)
        mi.submenu = sub
        // Show the current value next to the title, e.g. "Mode: Transcribe".
        if let current = items.first(where: { $0.state == .on }) {
            mi.title = "\(title): \(current.title)"
        }
        return mi
    }
}

final class ClosureMenuItem: NSMenuItem {
    private let run: () -> Void

    init(title: String, keyEquivalent: String, run: @escaping () -> Void) {
        self.run = run
        super.init(title: title, action: #selector(fire), keyEquivalent: keyEquivalent)
        target = self
    }

    required init(coder: NSCoder) { fatalError("not used") }

    @objc private func fire() {
        // Let the menu close before running (windows / recording).
        DispatchQueue.main.async { self.run() }
    }
}
