import AppKit
import SwiftUI

/// One correction the LLM made that is not in the vocabulary yet.
struct RuleSuggestion: Identifiable, Hashable {
    let id = UUID()
    let from: String
    let to: String
    var include = true

    /// Parses "heard => intended".
    static func parse(_ line: String) -> RuleSuggestion? {
        let parts = line.components(separatedBy: "=>")
        guard parts.count == 2 else { return nil }
        let a = parts[0].trimmingCharacters(in: .whitespaces), b = parts[1].trimmingCharacters(in: .whitespaces)
        guard !a.isEmpty, !b.isEmpty, Vocabulary.key(a) != Vocabulary.key(b) else { return nil }
        return RuleSuggestion(from: a, to: b)
    }
}

/// Suggestions the user explicitly said "No" to; never offered again.
final class RejectedSuggestions {
    private let file = "rejected_suggestions.json"
    private(set) var keys: Set<String>

    init() { keys = Set(Storage.load([String].self, file) ?? []) }

    static func key(_ s: RuleSuggestion) -> String { Vocabulary.key(s.from) + "=>" + Vocabulary.key(s.to) }
    func contains(_ s: RuleSuggestion) -> Bool { keys.contains(Self.key(s)) }
    func add(_ items: [RuleSuggestion]) { items.forEach { keys.insert(Self.key($0)) }; Storage.save(Array(keys).sorted(), file) }
    func clear() { keys = []; Storage.save([String](), file) }
}

@MainActor
final class SuggestionModel: ObservableObject {
    @Published var items: [RuleSuggestion] = []
    @Published var remaining: Double = 3       // seconds left before fading out
    @Published var total: Double = 3
    @Published var paused = false
}

/// Small non-activating popup: "Add to vocabulary?  [No] [Yes]".
/// Defaults to No: without a click it fades out after the timeout. Never takes keyboard focus,
/// so typing in the app you dictated into is not interrupted.
@MainActor
final class SuggestionController {
    private let panel: NSPanel
    private let model = SuggestionModel()
    private var timer: Timer?
    private var onYes: (([RuleSuggestion]) -> Void)?
    private var onNo: (([RuleSuggestion]) -> Void)?
    private var fading = false

    var isShowing: Bool { panel.isVisible }

    init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 360, height: 120),
                        styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        panel.level = .statusBar
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true
        panel.hidesOnDeactivate = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        let view = SuggestionView(
            model: model,
            yes: { [weak self] in self?.answer(true) },
            no: { [weak self] in self?.answer(false) },
            hover: { [weak self] inside in self?.model.paused = inside })
        panel.contentView = HUDHostingView(rootView: view)
    }

    /// Show next to `anchor` (the HUD frame): below it when there is room, otherwise above.
    func show(_ items: [RuleSuggestion], anchor: NSRect, scale: CGFloat, opacity: CGFloat, timeout: Double,
              yes: @escaping ([RuleSuggestion]) -> Void, no: @escaping ([RuleSuggestion]) -> Void) {
        dismiss(animated: false)
        onYes = yes
        onNo = no
        model.items = items
        model.total = max(1, timeout)
        model.remaining = model.total
        model.paused = false
        fading = false

        let width = max(340, min(anchor.width, 520))
        let height = (78 + CGFloat(items.count) * 24) * min(max(scale, 0.8), 1.3)
        panel.setContentSize(NSSize(width: width, height: height))
        let screen = NSScreen.screens.first { $0.frame.intersects(anchor) }?.visibleFrame ?? NSScreen.main?.visibleFrame ?? .zero
        var o = NSPoint(x: anchor.midX - width / 2, y: anchor.minY - height - 8)
        if o.y < screen.minY { o.y = anchor.maxY + 8 }
        o.x = min(max(o.x, screen.minX), screen.maxX - width)
        o.y = min(max(o.y, screen.minY), screen.maxY - height)
        panel.setFrameOrigin(o)
        panel.alphaValue = opacity
        panel.orderFrontRegardless()
        AppLog.write("suggest: \(items.map { "\($0.from) => \($0.to)" })")

        timer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, !self.fading else { return }
                if self.model.paused { return }                 // mouse over the popup: wait
                self.model.remaining -= 0.05
                if self.model.remaining <= 0 { self.timeoutFade() }
            }
        }
    }

    /// No answer in time: counts as "No" for now, but may be offered again later.
    private func timeoutFade() {
        fading = true
        timer?.invalidate(); timer = nil
        AppLog.write("suggest: timed out")
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 1.0
            panel.animator().alphaValue = 0
        }, completionHandler: { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.fading else { return }
                self.panel.orderOut(nil)
                self.fading = false
            }
        })
    }

    private func answer(_ yes: Bool) {
        let chosen = model.items.filter(\.include)
        let all = model.items
        if yes { onYes?(chosen) } else { onNo?(all) }
        AppLog.write("suggest: \(yes ? "yes \(chosen.count)" : "no")")
        dismiss(animated: true)
    }

    func dismiss(animated: Bool) {
        timer?.invalidate(); timer = nil
        fading = false
        guard panel.isVisible else { return }
        if animated {
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.15
                panel.animator().alphaValue = 0
            }, completionHandler: { [weak self] in MainActor.assumeIsolated { self?.panel.orderOut(nil) } })
        } else {
            panel.orderOut(nil)
        }
    }
}

struct SuggestionView: View {
    @ObservedObject var model: SuggestionModel
    let yes: () -> Void
    let no: () -> Void
    let hover: (Bool) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: "character.book.closed").foregroundStyle(.secondary)
                Text(model.items.count == 1 ? "Add this correction to the vocabulary?"
                                            : "Add these corrections to the vocabulary?")
                    .font(.system(size: 12, weight: .semibold)).foregroundStyle(.white)
                Spacer()
            }
            ForEach($model.items) { $item in
                HStack(spacing: 6) {
                    if model.items.count > 1 {
                        Button { item.include.toggle() } label: {
                            Image(systemName: item.include ? "checkmark.square.fill" : "square")
                                .foregroundStyle(item.include ? Color.accentColor : .secondary)
                        }
                        .buttonStyle(.plain)
                    }
                    Text(item.from).strikethrough().foregroundStyle(.secondary)
                    Image(systemName: "arrow.right").font(.system(size: 10)).foregroundStyle(.secondary)
                    Text(item.to).fontWeight(.medium).foregroundStyle(.white)
                    Spacer()
                }
                .font(.system(size: 13))
                .lineLimit(1)
            }
            HStack {
                ProgressView(value: max(0, model.remaining), total: model.total)
                    .progressViewStyle(.linear).tint(model.paused ? .gray : .accentColor)
                    .frame(maxWidth: .infinity)
                Button("No", action: no).buttonStyle(PopupButtonStyle(prominent: true))   // the default answer
                Button("Yes", action: yes).buttonStyle(PopupButtonStyle(prominent: false))
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(RoundedRectangle(cornerRadius: 12).fill(Color(white: 0.13).opacity(0.97)))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.white.opacity(0.12)))
        .onHover(perform: hover)
        .environment(\.colorScheme, .dark)
    }
}

/// Looks the same whether or not the popup is the key window (it never is).
struct PopupButtonStyle: ButtonStyle {
    let prominent: Bool
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: prominent ? .semibold : .regular))
            .foregroundStyle(.white)
            .padding(.horizontal, 14).padding(.vertical, 4)
            .background(Capsule().fill(prominent ? Color.accentColor : Color.white.opacity(0.14)))
            .opacity(configuration.isPressed ? 0.7 : 1)
            .contentShape(Capsule())
    }
}
