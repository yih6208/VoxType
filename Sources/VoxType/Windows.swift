import AppKit
import SwiftUI

// MARK: - Floating recording indicator

@MainActor
final class HUDController {
    private var panel: NSPanel
    private unowned let state: AppState
    private var healing = false

    init(state: AppState) {
        self.state = state
        panel = Self.makePanel(state)
    }

    private static func makePanel(_ state: AppState) -> NSPanel {
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 420, height: 110),
                            styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.ignoresMouseEvents = true
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        let host = HUDHostingView(rootView: HUDView().environmentObject(state))
        host.frame = panel.contentRect(forFrameRect: panel.frame)
        panel.contentView = host
        return panel
    }

    /// Size of the panel for the current settings.
    static func size(_ st: AppSettings) -> NSSize {
        let k = CGFloat(st.hudScale)
        let lines = CGFloat(max(1, min(st.hudPreviewLines, 6)))
        return NSSize(width: CGFloat(st.hudWidth) * k, height: (56 + 17 * lines) * k)
    }

    private func targetScreen() -> NSScreen? {
        let mouse = NSEvent.mouseLocation
        return NSScreen.screens.first { $0.frame.contains(mouse) } ?? NSScreen.main
    }

    /// Resize and place the panel according to the settings.
    func layout() {
        let st = state.settings
        let size = Self.size(st)
        panel.alphaValue = CGFloat(min(max(st.hudOpacity, 0.3), 1.0))
        panel.setContentSize(size)
        panel.contentView?.frame = NSRect(origin: .zero, size: size)
        guard let f = targetScreen()?.visibleFrame else { return }
        let m: CGFloat = 24, bottom: CGFloat = 80
        var o: NSPoint
        switch st.hudPosition {
        case .bottomCenter: o = NSPoint(x: f.midX - size.width / 2, y: f.minY + bottom)
        case .topCenter:    o = NSPoint(x: f.midX - size.width / 2, y: f.maxY - size.height - m)
        case .center:       o = NSPoint(x: f.midX - size.width / 2, y: f.midY - size.height / 2)
        case .bottomLeft:   o = NSPoint(x: f.minX + m, y: f.minY + m)
        case .bottomRight:  o = NSPoint(x: f.maxX - size.width - m, y: f.minY + m)
        case .topLeft:      o = NSPoint(x: f.minX + m, y: f.maxY - size.height - m)
        case .topRight:     o = NSPoint(x: f.maxX - size.width - m, y: f.maxY - size.height - m)
        case .nearCursor:
            let p = NSEvent.mouseLocation
            o = NSPoint(x: p.x - size.width / 2, y: p.y - size.height - 28)
            if o.y < f.minY + 8 { o.y = p.y + 28 }            // no room below → show above the pointer
        case .custom:
            o = NSPoint(x: f.minX + CGFloat(st.hudCustomX) * f.width - size.width / 2,
                        y: f.minY + CGFloat(st.hudCustomY) * f.height)
        }
        // Keep it fully on screen.
        o.x = min(max(o.x, f.minX), f.maxX - size.width)
        o.y = min(max(o.y, f.minY), f.maxY - size.height)
        panel.setFrameOrigin(o)
    }

    func show() {
        layout()
        panel.orderFrontRegardless()
        let wasVisible = panel.isVisible
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { [weak self] in
            guard let self else { return }
            let ok = self.logState("show", wasVisible)
            // Self-heal: if the window server did not put the panel on screen, rebuild it once.
            if !ok, !self.healing, self.state.phase != .idle {
                self.healing = true
                self.panel.orderOut(nil)
                self.panel = Self.makePanel(self.state)
                AppLog.write("hud recreated")
                self.show()
                DispatchQueue.main.asyncAfter(deadline: .now() + 1) { self.healing = false }
            }
        }
    }

    // MARK: Drag-to-place

    private var dragStartMouse: NSPoint?
    private var dragStartOrigin: NSPoint = .zero

    func beginPositioning() {
        panel.ignoresMouseEvents = false
        show()
    }

    /// Called from the HUD's drag gesture.
    func drag(ended: Bool) {
        let mouse = NSEvent.mouseLocation
        if dragStartMouse == nil { dragStartMouse = mouse; dragStartOrigin = panel.frame.origin }
        guard let start = dragStartMouse else { return }
        panel.setFrameOrigin(NSPoint(x: dragStartOrigin.x + mouse.x - start.x, y: dragStartOrigin.y + mouse.y - start.y))
        if ended { dragStartMouse = nil }
    }

    /// Stop positioning and return the new position as fractions of the screen.
    func endPositioning() -> (x: Double, y: Double)? {
        panel.ignoresMouseEvents = true
        dragStartMouse = nil
        guard let f = (panel.screen ?? targetScreen())?.visibleFrame else { return nil }
        let fr = panel.frame
        return (Double((fr.midX - f.minX) / f.width), Double((fr.minY - f.minY) / f.height))
    }

    func hide() {
        panel.orderOut(nil)
        AppLog.write("hud hide")
    }

    /// Where the HUD is (or would be) on screen; the suggestion popup is placed next to it.
    var frame: NSRect {
        if !panel.isVisible { layout() }
        return panel.frame
    }

    @discardableResult
    private func logState(_ what: String, _ visibleAfterOrder: Bool) -> Bool {
        let onScreen = (CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] ?? [])
            .contains { ($0["kCGWindowNumber"] as? Int) == panel.windowNumber }
        let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "?"
        let policy = NSApp.activationPolicy() == .regular ? "regular" : "accessory"
        let wins = NSApp.windows.filter { $0.isVisible && $0 !== panel }.map { $0.title }.filter { !$0.isEmpty }
        AppLog.write("hud \(what): front=\(front) policy=\(policy) isVisible=\(visibleAfterOrder) " +
                     "onScreen=\(onScreen) occluded=\(!panel.occlusionState.contains(.visible)) " +
                     "frame=\(Int(panel.frame.minX)),\(Int(panel.frame.minY)) appWindows=\(wins)")
        return onScreen && panel.occlusionState.contains(.visible)
    }
}

/// The HUD panel never becomes key, so let the first click start a drag directly.
final class HUDHostingView<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

struct HUDView: View {
    @EnvironmentObject var state: AppState

    private var k: CGFloat { CGFloat(state.settings.hudScale) }

    var body: some View {
        let size = HUDController.size(state.settings)
        VStack(alignment: .leading, spacing: 8 * k) {
            HStack(spacing: 10 * k) {
                icon
                Text(title).font(.system(size: 13 * k, weight: .semibold)).lineLimit(1)
                if state.phase == .recording {
                    Text(String(format: "%d:%02d", Int(state.elapsed) / 60, Int(state.elapsed) % 60))
                        .font(.system(size: 12 * k).monospacedDigit()).foregroundStyle(.secondary)
                    LevelBars(level: state.level, scale: k)       // waveform on the same row as the title
                        .frame(maxWidth: .infinity)
                } else {
                    Spacer()
                }
                Text(badge)
                    .font(.system(size: 11 * k, weight: .medium))
                    .padding(.horizontal, 7 * k).padding(.vertical, 2 * k)
                    .background(Capsule().fill(state.activeMode == .translate ? Color.purple.opacity(0.35) : Color.blue.opacity(0.3)))
            }
            if state.hudPositioning {
                Text("Drag me where you want the HUD, then click Done in Settings.")
                    .font(.system(size: 12 * k)).foregroundStyle(.secondary)
            } else {
                if !state.partialText.isEmpty {
                    Text(state.partialText)
                        .font(.system(size: 13 * k))
                        .foregroundStyle(state.phase == .recording ? .secondary : .primary)
                        .lineLimit(max(1, state.settings.hudPreviewLines)).truncationMode(.head)
                } else if state.phase == .recording {
                    Text(hint).font(.system(size: 11 * k)).foregroundStyle(.tertiary)
                }
            }
        }
        .padding(14 * k)
        .frame(width: size.width, height: size.height, alignment: .topLeading)
        .background(RoundedRectangle(cornerRadius: 14 * k).fill(.ultraThickMaterial))
        .overlay(RoundedRectangle(cornerRadius: 14 * k)
            .strokeBorder(state.hudPositioning ? Color.accentColor : .white.opacity(0.12),
                          style: StrokeStyle(lineWidth: state.hudPositioning ? 2 : 1, dash: state.hudPositioning ? [6, 4] : [])))
        .contentShape(Rectangle())
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { _ in if state.hudPositioning { state.hudDrag(ended: false) } }
            .onEnded { _ in if state.hudPositioning { state.hudDrag(ended: true) } })
        .environment(\.colorScheme, .dark)
    }

    private var hint: String {
        switch state.settings.hotkeyMode {
        case .hold: return "Release the shortcut to paste · Esc to cancel"
        case .toggle: return "Press the shortcut again to send · Esc to cancel"
        case .hybrid: return state.latched ? "Press the shortcut again to send · Esc to cancel" : "Release to paste (short tap keeps recording) · Esc to cancel"
        }
    }

    private var badge: String {
        state.activeMode == .translate ? "Translate → \(state.settings.translateTarget)" : "Transcribe"
    }

    private var title: String {
        switch state.phase {
        case .idle: return "VoxType"
        case .recording: return "Recording"
        case .transcribing:
            if case .loading = state.engine.status { return "Loading model…" }
            return "Transcribing…"
        case .processing(let s): return s
        case .done(let s): return s
        case .failed(let s): return s
        }
    }

    @ViewBuilder private var icon: some View {
        switch state.phase {
        case .recording:
            Circle().fill(.red).frame(width: 10 * k, height: 10 * k)
                .shadow(color: .red, radius: 4 + CGFloat(state.level) * 6)
        case .transcribing, .processing:
            ProgressView().controlSize(.small).scaleEffect(k)
        case .done:
            Image(systemName: "checkmark.circle.fill").font(.system(size: 13 * k)).foregroundStyle(.green)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 13 * k)).foregroundStyle(.yellow)
        case .idle:
            Image(systemName: state.hudPositioning ? "arrow.up.and.down.and.arrow.left.and.right" : "mic")
        }
    }
}

struct LevelBars: View {
    let level: Float
    var scale: CGFloat = 1

    var body: some View {
        GeometryReader { geo in
            let bar = 3 * scale, gap = 2.5 * scale
            let count = max(4, Int((geo.size.width + gap) / (bar + gap)))
            TimelineView(.animation(minimumInterval: 0.05)) { ctx in
                let t = ctx.date.timeIntervalSinceReferenceDate
                HStack(spacing: gap) {
                    ForEach(0..<count, id: \.self) { i in
                        let wave = (sin(t * 9 + Double(i) * 0.7) + 1) / 2
                        let h = (2 + CGFloat(level) * 14 * CGFloat(0.35 + 0.65 * wave)) * scale
                        Capsule().fill(Color.red.opacity(0.85)).frame(width: bar, height: h)
                    }
                }
                .frame(width: geo.size.width, height: geo.size.height)
            }
        }
        .frame(height: 16 * scale)
    }
}

// MARK: - Debug log (~/Library/Logs/VoxType/app.log)

enum AppLog {
    private static let url = Storage.logDir.appendingPathComponent("app.log")
    private static let fmt: DateFormatter = { let f = DateFormatter(); f.dateFormat = "HH:mm:ss.SSS"; return f }()

    static func write(_ msg: String) {
        let line = "\(fmt.string(from: Date())) \(msg)\n"
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile(); h.write(Data(line.utf8)); try? h.close()
        } else {
            try? Data(line.utf8).write(to: url)
        }
    }
}

// MARK: - Regular windows (settings / onboarding)

@MainActor
final class WindowManager: NSObject, NSWindowDelegate {
    static let shared = WindowManager()
    private var windows: [String: NSWindow] = [:]

    func showSettings(tab: SettingsTab = .general) {
        SettingsNav.shared.tab = tab
        show(id: "settings", title: "VoxType Settings", size: NSSize(width: 720, height: 560)) {
            SettingsView().environmentObject(AppState.shared).environmentObject(SettingsNav.shared)
        }
    }

    func showOnboarding() {
        show(id: "onboarding", title: "Welcome to VoxType", size: NSSize(width: 560, height: 500)) {
            OnboardingView().environmentObject(AppState.shared)
        }
    }

    func close(_ id: String) { windows[id]?.close() }

    func resize(_ id: String, height: Double) {
        guard height > 0, let w = windows[id] else { return }
        w.setContentSize(NSSize(width: w.contentView?.frame.width ?? 720, height: height))
    }

    /// Debug (scripts/settings_shots.sh): the window's content as PNG, drawn by the app itself (no screen recording
    /// permission needed, works on any Space).
    func snapshot(_ id: String, to path: String) -> Bool {
        guard let w = windows[id], let v = w.contentView?.superview ?? w.contentView else { return false }
        guard let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { return false }
        v.cacheDisplay(in: v.bounds, to: rep)
        guard let png = rep.representation(using: .png, properties: [:]) else { return false }
        return (try? png.write(to: URL(fileURLWithPath: path))) != nil
    }

    private func show<V: View>(id: String, title: String, size: NSSize, content: () -> V) {
        if let w = windows[id] {
            NSApp.activate(ignoringOtherApps: true)
            w.makeKeyAndOrderFront(nil)
            return
        }
        let w = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                         styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        w.title = title
        w.isReleasedWhenClosed = false
        w.contentViewController = NSHostingController(rootView: content())
        w.setContentSize(size)
        w.center()
        w.delegate = self
        w.identifier = NSUserInterfaceItemIdentifier(id)
        windows[id] = w
        // Stay an agent (.accessory): only agent apps can float the HUD over other apps' fullscreen Spaces.
        NSApp.activate(ignoringOtherApps: true)
        w.makeKeyAndOrderFront(nil)
    }

    func windowWillClose(_ n: Notification) {
        guard let w = n.object as? NSWindow, let id = w.identifier?.rawValue else { return }
        windows[id] = nil
    }
}

// MARK: - App entry

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusBar: StatusBarController?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        MainActor.assumeIsolated {
            statusBar = StatusBarController(state: AppState.shared)
            AppState.shared.launch()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { AppState.shared.engine.stop() }
    }
}

@main
struct VoxTypeApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate

    // The menu bar item is AppKit (StatusBarController); windows are managed by WindowManager.
    var body: some Scene {
        Settings { EmptyView() }
            .commands {
                CommandGroup(replacing: .appSettings) {
                    Button("Settings…") { WindowManager.shared.showSettings() }.keyboardShortcut(",")
                }
            }
    }
}
