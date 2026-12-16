// Inkling 2 Mini on-device chat: load the model folder from Documents (put it there with Finder / Files; the app
// enables file sharing) once, then chat through libtfinkling2.a's session API (Inkling 2 chat template with
// reasoning off, streamed reply, tok/s and peak memory footprint). The toolbar menu keeps the fixed greedy check,
// which verifies the engine against the verified Q8 reference ids.
import Darwin
import SwiftUI
import UIKit

/// Fixed greedy check prompt (token 9419) and verified Q8 resident reference ids (32 tokens).
let promptTokens: [UInt32] = [9419]
let newTokens = 32
let contextTokens = 4096
let replyTokens = 512
let referenceIds: [UInt32] = [198, 28, 68014, 145039, 150299, 12, 1737, 145037, 68014, 149859, 196987, 196973, 220, 9419,
                              150058, 10, 69981, 33, 20, 11, 196992, 2, 85738, 69032, 26, 199792, 42, 198305, 148321,
                              198766, 46, 147463]

func footprint() -> (now: UInt64, peak: UInt64) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return kr == KERN_SUCCESS ? (info.phys_footprint, info.ledger_phys_footprint_peak > 0 ? UInt64(info.ledger_phys_footprint_peak) : info.phys_footprint) : (0, 0)
}

func gib(_ b: UInt64) -> String { String(format: "%.2f GiB", Double(b) / 1073741824.0) }

func errorName(_ s: TFInkling2Stats) -> String {
    withUnsafeBytes(of: s.error_name) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
}

/// Expert cache sizes offered in the menu. With Q8 resident weights (~1.1 GB), a 1024 MB expert cache peaks at
/// ~2.90 GiB (fits inside iOS's default 3.28 GiB cap with ~380 MB headroom) and never changes the output.
let expertCacheChoices = [128, 512, 1024, 1536, 2048, 2560, 3072]
let expertCacheKey = "inkling2ExpertCacheMB"
func expertCacheMB() -> Int {
    let v = UserDefaults.standard.integer(forKey: expertCacheKey)
    return expertCacheChoices.contains(v) ? v : 1024
}

let launchMono = ProcessInfo.processInfo.systemUptime
var lifecycleInstalled = false

func installLifecycleObservers() {
    if lifecycleInstalled { return }
    lifecycleInstalled = true
    let nc = NotificationCenter.default
    let logEvt: (String) -> Void = { tag in
        let dt = ProcessInfo.processInfo.systemUptime - launchMono
        let th = ProcessInfo.processInfo.thermalState.rawValue
        let lpm = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
        let appState = UIApplication.shared.applicationState.rawValue
        print(String(format: "TFI2 evt t=%.1fs %s thermal=%d lpm=%d state=%d", dt, (tag as NSString).utf8String!, th, lpm, appState))
        fflush(stdout)
    }
    nc.addObserver(forName: UIApplication.willResignActiveNotification, object: nil, queue: .main) { _ in logEvt("resign_active") }
    nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { _ in logEvt("background") }
    nc.addObserver(forName: UIApplication.protectedDataWillBecomeUnavailableNotification, object: nil, queue: .main) { _ in logEvt("locking") }
    nc.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) { _ in logEvt("thermal_chg") }
    nc.addObserver(forName: NSNotification.Name.NSProcessInfoPowerStateDidChange, object: nil, queue: .main) { _ in logEvt("power_chg") }
}

/// The phone profile: int8 resident weights and the chosen expert cache.
func setProfile() {
    setenv("TF_INKLING2_RESIDENT_Q8", "1", 0)
    let overwrite: Int32 = ProcessInfo.processInfo.environment["TF_INKLING2_AUTOCHAT"] == nil ? 1 : 0
    setenv("TF_INKLING2_EXPERT_CACHE_MB", String(expertCacheMB()), overwrite)
    DispatchQueue.main.async {
        installLifecycleObservers()
        if ProcessInfo.processInfo.environment["TF_INKLING2_KEEP_AWAKE"] == "1" {
            UIApplication.shared.isIdleTimerDisabled = true
        }
    }
}

func modelDir() -> URL? {
    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    if FileManager.default.fileExists(atPath: docs.appendingPathComponent("config.json").path) { return docs }
    let kids = (try? FileManager.default.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
    return kids.first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("config.json").path) }
}

/// What one turn's C callback sees: the stop flag (set from the main thread) and where pieces go.
final class TurnBox {
    private let lock = NSLock()
    private var stopped = false
    let deliver: (String) -> Void
    init(deliver: @escaping (String) -> Void) { self.deliver = deliver }
    var stop: Bool {
        get { lock.lock(); defer { lock.unlock() }; return stopped }
        set { lock.lock(); stopped = newValue; lock.unlock() }
    }
}

struct ChatMessage: Identifiable {
    enum Role { case user, assistant, note }
    let id = UUID()
    let role: Role
    var text: String
}

@MainActor final class Chat: ObservableObject {
    enum Phase: Equatable { case idle, loading, ready, generating, failed(String) }
    @Published var messages: [ChatMessage] = []
    @Published var phase: Phase = .idle
    @Published var status = ""
    @Published var sampling = false
    @Published var checkLines: [String] = []
    @Published var checking = false

    /// Every session call runs on this queue: the session is not thread-safe.
    private let queue = DispatchQueue(label: "tfinkling2.session", qos: .userInitiated)
    private nonisolated(unsafe) var session: OpaquePointer?
    private var box: TurnBox?

    func load() {
        guard phase == .idle || phase.isFailure else { return }
        guard let dir = modelDir() else {
            phase = .failed("No model: copy the inkling-2-mini folder (with config.json) into the app's Documents.")
            return
        }
        phase = .loading
        status = "limit \(gib(UInt64(os_proc_available_memory()))) available"
        print("TFI2 before load: \(status), footprint \(gib(footprint().now)), cache \(expertCacheMB()) MB, thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        setProfile()
        queue.async {
            var stats = TFInkling2Stats()
            let s = dir.path.withCString { tf_inkling2_open($0, contextTokens, &stats) }
            let fp = footprint()
            let err = errorName(stats)
            DispatchQueue.main.async {
                self.session = s
                if s == nil {
                    self.phase = .failed("load failed: \(err)")
                } else {
                    self.phase = .ready
                    self.status = String(format: "loaded %@ in %.1f s, peak %@", dir.lastPathComponent, stats.load_seconds, gib(fp.peak))
                    print("TFI2 " + self.status)
                    // Headless test hook: `devicectl device process launch --console -e '{"TF_INKLING2_AUTOCHAT":"..."}'`
                    // sends one turn on launch and prints the reply and stats to stdout.
                    if let q = ProcessInfo.processInfo.environment["TF_INKLING2_AUTOCHAT"], !q.isEmpty { self.send(q) }
                }
                if s == nil { print("TFI2 load failed: \(err), peak \(gib(fp.peak)), now \(gib(fp.now)), available after \(gib(UInt64(os_proc_available_memory()))), cache \(expertCacheMB()) MB") }
            }
        }
    }

    func send(_ text: String) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard phase == .ready, !text.isEmpty, let s = session else { return }
        messages.append(ChatMessage(role: .user, text: text))
        messages.append(ChatMessage(role: .assistant, text: ""))
        let index = messages.count - 1
        phase = .generating
        let box = TurnBox { piece in
            DispatchQueue.main.async { if index < self.messages.count { self.messages[index].text += piece } }
        }
        self.box = box
        let temperature: Float = sampling ? 0.7 : 0
        let user = Unmanaged.passRetained(box).toOpaque()
        queue.async {
            var stats = TFInkling2Stats()
            let piece: TFInkling2Piece = { user, bytes, len in
                let box = Unmanaged<TurnBox>.fromOpaque(user!).takeUnretainedValue()
                if let bytes, len > 0 {
                    let data = UnsafeRawBufferPointer(start: bytes, count: len)
                    box.deliver(String(decoding: data, as: UTF8.self))
                }
                return box.stop ? 1 : 0
            }
            let rc = text.withCString { tf_inkling2_chat(s, $0, strlen($0), replyTokens, temperature, piece, user, &stats) }
            Unmanaged<TurnBox>.fromOpaque(user).release()
            let fp = footprint()
            let err = errorName(stats)
            DispatchQueue.main.async {
                self.box = nil
                self.phase = .ready
                if rc != 0 {
                    if index < self.messages.count, self.messages[index].text.isEmpty { self.messages.remove(at: index) }
                    let why = err == "ContextFull" ? "context full (\(contextTokens) tokens): start a new chat" : "error: \(err)"
                    self.messages.append(ChatMessage(role: .note, text: why))
                }
                self.status = String(format: "prefill %u tok %.1f tok/s · decode %u tok %.1f tok/s · ctx %u · peak %@",
                                     stats.prompt_tokens, stats.prefill_tokens_per_second, stats.generated,
                                     stats.decode_tokens_per_second, stats.context_tokens, gib(fp.peak))
                if ProcessInfo.processInfo.environment["TF_INKLING2_AUTOCHAT"] != nil {
                    let ts = ProcessInfo.processInfo.thermalState.rawValue
                    print("TFI2 reply: " + (index < self.messages.count ? self.messages[index].text : ""))
                    print("TFI2 rc \(rc) thermal=\(ts) " + self.status)
                }
            }
        }
    }

    func stop() { box?.stop = true }

    func newChat() {
        guard phase == .ready, let s = session else { return }
        messages = []
        queue.async {
            let rc = tf_inkling2_reset(s)
            DispatchQueue.main.async {
                if rc != 0 { self.phase = .failed("reset failed") }
            }
        }
    }

    /// Fixed greedy prompt check against verified Q8 reference ids. Closes the chat session first so two copies do not coexist.
    func greedyCheck() {
        guard phase == .ready || phase.isFailure || phase == .idle, let dir = modelDir() else { return }
        checking = true
        checkLines = ["model: \(dir.lastPathComponent)", "limit: \(gib(UInt64(os_proc_available_memory()))) available"]
        let s = session
        session = nil
        phase = .loading
        setProfile()
        queue.async {
            if let s { tf_inkling2_close(s) }
            var stats = TFInkling2Stats()
            var out = [UInt32](repeating: 0, count: newTokens)
            let rc = dir.path.withCString { p in
                tf_inkling2_greedy(p, promptTokens, promptTokens.count, &out, newTokens, contextTokens, &stats)
            }
            let fp = footprint()
            var r: [String] = []
            if rc != 0 { r.append("error: \(errorName(stats))") }
            r.append(String(format: "load %.1f s, prefill %.2f s", stats.load_seconds, stats.prefill_seconds))
            r.append(String(format: "decode %.2f tok/s (%u tokens)", stats.decode_tokens_per_second, stats.generated))
            r.append("peak footprint \(gib(fp.peak)), now \(gib(fp.now))")
            let ids = Array(out.prefix(Int(stats.generated)))
            r.append(ids == referenceIds ? "ids MATCH the Q8 reference" : "ids DIFFER from the Q8 reference")
            r.append("ids: " + ids.map(String.init).joined(separator: " "))
            print(r.joined(separator: "\n"))
            DispatchQueue.main.async {
                self.checkLines += r
                self.checking = false
                self.messages = []
                self.phase = .idle
                self.load()
            }
        }
    }
}

extension Chat.Phase {
    var isFailure: Bool { if case .failed = self { return true } else { return false } }
}

enum TFTheme {
    static let bg = Color(red: 0.031, green: 0.031, blue: 0.047)            // #08080c
    static let surface = Color(red: 0.082, green: 0.082, blue: 0.118)       // #15151e
    static let surfaceRaised = Color(red: 0.118, green: 0.118, blue: 0.169) // #1e1e2b
    static let border = Color.white.opacity(0.09)
    static let magenta = Color(red: 1.0, green: 0.0, blue: 1.0)             // #ff00ff
    static let hotpink = Color(red: 1.0, green: 0.412, blue: 0.706)         // #ff69b4
    static let lavender = Color(red: 0.902, green: 0.722, blue: 1.0)        // #e6b8ff
    static let deepMagenta = Color(red: 0.780, green: 0.082, blue: 0.522)   // #c71585
    static let textSoft = Color(red: 0.824, green: 0.816, blue: 0.863)      // #d2d0dc
    static let textMuted = Color(red: 0.596, green: 0.580, blue: 0.659)     // #9894a8
    static let textDim = Color(red: 0.396, green: 0.380, blue: 0.471)       // #656178

    static let accentGradient = LinearGradient(
        colors: [Color(red: 1.0, green: 0.467, blue: 0.784), magenta, Color(red: 0.847, green: 0.588, blue: 1.0)],
        startPoint: .leading, endPoint: .trailing
    )
    static let userBubbleGradient = LinearGradient(
        colors: [deepMagenta, Color(red: 0.486, green: 0.157, blue: 0.725)],
        startPoint: .topLeading, endPoint: .bottomTrailing
    )
}

struct TensorFoldLogoIcon: View {
    let size: CGFloat
    private static let cachedImage: UIImage? = {
        guard let url = Bundle.main.url(forResource: "tensorfold-logo", withExtension: "png") else { return nil }
        return UIImage(contentsOfFile: url.path)
    }()

    var body: some View {
        if let uiImage = Self.cachedImage {
            Image(uiImage: uiImage)
                .resizable()
                .interpolation(.high)
                .aspectRatio(contentMode: .fit)
                .frame(width: size, height: size)
        } else {
            Image(systemName: "sparkles")
                .font(.system(size: size * 0.85))
                .foregroundStyle(TFTheme.accentGradient)
                .frame(width: size, height: size)
        }
    }
}

struct Bubble: View {
    let message: ChatMessage
    let isStreaming: Bool

    var body: some View {
        switch message.role {
        case .note:
            Text(message.text)
                .font(.caption)
                .foregroundStyle(TFTheme.textMuted)
                .padding(.horizontal, 12).padding(.vertical, 6)
                .background(TFTheme.surfaceRaised.opacity(0.85), in: Capsule())
                .overlay(Capsule().stroke(TFTheme.border, lineWidth: 1))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 4)
        case .user:
            HStack {
                Spacer(minLength: 48)
                Text(message.text)
                    .font(.body)
                    .foregroundStyle(.white)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14).padding(.vertical, 10)
                    .background(TFTheme.userBubbleGradient, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(Color.white.opacity(0.14), lineWidth: 0.75))
                    .shadow(color: TFTheme.deepMagenta.opacity(0.28), radius: 8, y: 3)
            }
        case .assistant:
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        TensorFoldLogoIcon(size: 15)
                        Text("Inkling 2 Mini")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(TFTheme.lavender.opacity(0.9))
                        if isStreaming {
                            ProgressView()
                                .controlSize(.mini)
                                .tint(TFTheme.hotpink)
                        }
                    }
                    if message.text.isEmpty {
                        Text("Thinking...")
                            .font(.body)
                            .foregroundStyle(TFTheme.textMuted)
                            .italic()
                    } else {
                        Text(message.text)
                            .font(.body)
                            .lineSpacing(3)
                            .foregroundStyle(TFTheme.textSoft)
                            .textSelection(.enabled)
                    }
                }
                .padding(.horizontal, 14).padding(.vertical, 11)
                .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(TFTheme.border, lineWidth: 1))
                .contextMenu {
                    if !message.text.isEmpty {
                        Button { UIPasteboard.general.string = message.text } label: {
                            Label("Copy reply", systemImage: "doc.on.doc")
                        }
                    }
                }
                Spacer(minLength: 28)
            }
        }
    }
}

struct ContentView: View {
    @StateObject var chat = Chat()
    @State var input = ""
    @State var showCheck = false
    @State var cacheMB = expertCacheMB()
    @FocusState var focused: Bool

    private let starterPrompts = [
        "Explain quantum entanglement in 3 simple sentences.",
        "Write a clean Swift function to check palindromes.",
        "Plan a 2-day weekend itinerary in Helsinki."
    ]

    var body: some View {
        NavigationStack {
            ZStack {
                backgroundBackdrop
                VStack(spacing: 0) {
                    ScrollViewReader { proxy in
                        ScrollView {
                            if chat.messages.isEmpty {
                                placeholder
                                    .frame(maxWidth: .infinity)
                                    .padding(.horizontal, 20)
                                    .padding(.top, 28)
                                    .padding(.bottom, 16)
                            } else {
                                LazyVStack(spacing: 12) {
                                    ForEach(chat.messages) { msg in
                                        let streaming = chat.phase == .generating && msg.id == chat.messages.last?.id
                                        Bubble(message: msg, isStreaming: streaming).id(msg.id)
                                    }
                                    Color.clear.frame(height: 6).id("end")
                                }
                                .padding(.horizontal, 14)
                                .padding(.top, 12)
                            }
                        }
                        .scrollDismissesKeyboard(.interactively)
                        .onChange(of: chat.messages.last?.text) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                        .onChange(of: chat.messages.count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                    }

                    telemetryBar
                    composerBar
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(.visible, for: .navigationBar)
            .toolbarBackground(TFTheme.bg.opacity(0.92), for: .navigationBar)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    VStack(spacing: 1) {
                        Text("Inkling 2 Mini")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.white)
                        HStack(spacing: 5) {
                            TensorFoldLogoIcon(size: 14)
                            Text("Powered by TensorFold · iPhone edition")
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(TFTheme.textMuted)
                        }
                    }
                }
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        chat.newChat()
                    } label: {
                        Image(systemName: "square.and.pencil")
                            .font(.system(size: 15, weight: .medium))
                    }
                    .tint(TFTheme.lavender)
                    .disabled(chat.phase != .ready || chat.messages.isEmpty)
                    .accessibilityLabel("New chat")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Menu {
                        Toggle("Sampling (T 0.7)", isOn: $chat.sampling)
                        Picker("Expert cache (next launch)", selection: $cacheMB) {
                            ForEach(expertCacheChoices, id: \.self) { Text($0 >= 1024 ? String(format: "%.1f GB", Double($0) / 1024) : "\($0) MB").tag($0) }
                        }
                        .pickerStyle(.menu)
                        .onChange(of: cacheMB) { _, v in UserDefaults.standard.set(v, forKey: expertCacheKey) }
                        Divider()
                        Button {
                            showCheck = true
                            chat.greedyCheck()
                        } label: {
                            Label("Run greedy check", systemImage: "checkmark.shield")
                        }
                        .disabled(chat.phase == .generating || chat.phase == .loading)
                        if !chat.checkLines.isEmpty {
                            Button {
                                showCheck = true
                            } label: {
                                Label("Last check result", systemImage: "doc.text.magnifyingglass")
                            }
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundStyle(TFTheme.lavender)
                    }
                }
            }
            .sheet(isPresented: $showCheck) {
                NavigationStack {
                    ZStack {
                        TFTheme.bg.ignoresSafeArea()
                        ScrollView {
                            let bodyText = chat.checking
                                ? (chat.checkLines + ["running..."]).joined(separator: "\n")
                                : chat.checkLines.joined(separator: "\n")
                            let matched = bodyText.contains("MATCH")
                            VStack(alignment: .leading, spacing: 12) {
                                HStack(spacing: 8) {
                                    TensorFoldLogoIcon(size: 18)
                                    Text(chat.checking ? "Verifying greedy reference..." : (matched ? "Reference Match" : "Check Output"))
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(chat.checking ? TFTheme.lavender : (matched ? Color.green : TFTheme.hotpink))
                                }
                                Text(bodyText)
                                    .font(.system(.footnote, design: .monospaced))
                                    .foregroundStyle(TFTheme.textSoft)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .padding(16)
                            .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(TFTheme.border, lineWidth: 1))
                            .padding()
                        }
                    }
                    .navigationTitle("Greedy check")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbarColorScheme(.dark, for: .navigationBar)
                    .toolbar {
                        ToolbarItem(placement: .topBarLeading) {
                            if !chat.checkLines.isEmpty {
                                Button("Copy") { UIPasteboard.general.string = chat.checkLines.joined(separator: "\n") }
                                    .tint(TFTheme.lavender)
                            }
                        }
                        ToolbarItem(placement: .topBarTrailing) {
                            Button("Done") { showCheck = false }
                                .tint(TFTheme.hotpink)
                        }
                    }
                }
                .preferredColorScheme(.dark)
            }
        }
        .preferredColorScheme(.dark)
        .onAppear { chat.load() }
    }

    private var backgroundBackdrop: some View {
        ZStack {
            TFTheme.bg
            RadialGradient(
                colors: [TFTheme.magenta.opacity(0.13), Color.clear],
                center: UnitPoint(x: 0.5, y: 0.02),
                startRadius: 10,
                endRadius: 340
            )
            RadialGradient(
                colors: [TFTheme.deepMagenta.opacity(0.09), Color.clear],
                center: UnitPoint(x: 0.88, y: 0.92),
                startRadius: 10,
                endRadius: 280
            )
        }
        .ignoresSafeArea()
    }

    private var statusDotColor: Color {
        switch chat.phase {
        case .ready: return Color(red: 0.30, green: 0.85, blue: 0.52)
        case .generating: return TFTheme.magenta
        case .loading, .idle: return TFTheme.hotpink
        case .failed: return Color.red
        }
    }

    @ViewBuilder private var telemetryBar: some View {
        if !chat.status.isEmpty {
            HStack(spacing: 7) {
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 6, height: 6)
                    .shadow(color: statusDotColor.opacity(0.7), radius: 3)
                Text(chat.status)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(TFTheme.textMuted)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 12).padding(.vertical, 6)
            .background(TFTheme.surface.opacity(0.82))
            .overlay(alignment: .top) { Rectangle().fill(TFTheme.border).frame(height: 0.5) }
        }
    }

    private var composerBar: some View {
        HStack(alignment: .bottom, spacing: 10) {
            TextField("Message Inkling 2...", text: $input, axis: .vertical)
                .lineLimit(1...5)
                .font(.body)
                .foregroundStyle(.white)
                .tint(TFTheme.hotpink)
                .focused($focused)
                .disabled(chat.phase != .ready)
                .onSubmit(send)
                .padding(.vertical, 8)
                .padding(.leading, 14)

            if chat.phase == .generating {
                Button { chat.stop() } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(.white)
                        .frame(width: 34, height: 34)
                        .background(TFTheme.deepMagenta, in: Circle())
                        .shadow(color: TFTheme.magenta.opacity(0.4), radius: 6)
                }
                .padding(4)
                .accessibilityLabel("Stop generating")
            } else {
                let canSend = chat.phase == .ready && !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                Button(action: send) {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 15, weight: .bold))
                        .foregroundStyle(canSend ? .white : TFTheme.textDim)
                        .frame(width: 34, height: 34)
                        .background {
                            if canSend {
                                Circle().fill(TFTheme.userBubbleGradient)
                            } else {
                                Circle().fill(TFTheme.surfaceRaised)
                            }
                        }
                }
                .disabled(!canSend)
                .padding(4)
                .accessibilityLabel("Send message")
            }
        }
        .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .stroke(focused ? TFTheme.hotpink.opacity(0.55) : TFTheme.border, lineWidth: 1)
        )
        .padding(.horizontal, 12)
        .padding(.top, 8)
        .padding(.bottom, 10)
        .background(TFTheme.bg.opacity(0.95))
    }

    private func formatCache(_ mb: Int) -> String {
        mb >= 1024 ? String(format: "%.1f GB", Double(mb) / 1024.0) : "\(mb) MB"
    }

    @ViewBuilder var placeholder: some View {
        VStack(spacing: 18) {
            ZStack {
                Circle()
                    .fill(TFTheme.magenta.opacity(0.14))
                    .frame(width: 78, height: 78)
                    .blur(radius: 10)
                Circle()
                    .fill(TFTheme.surface)
                    .frame(width: 64, height: 64)
                    .overlay(Circle().stroke(TFTheme.hotpink.opacity(0.35), lineWidth: 1))
                TensorFoldLogoIcon(size: 46)
            }

            VStack(spacing: 6) {
                Text("Inkling 2 Mini")
                    .font(.title2.weight(.bold))
                    .foregroundStyle(.white)

                HStack(spacing: 6) {
                    TensorFoldLogoIcon(size: 15)
                    Text("Powered by TensorFold, iPhone edition")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(TFTheme.lavender)
                }
                .padding(.horizontal, 12).padding(.vertical, 5)
                .background(TFTheme.surfaceRaised, in: Capsule())
                .overlay(Capsule().stroke(TFTheme.hotpink.opacity(0.32), lineWidth: 1))

                Text("On-device MoE · Q8 + NVFP4 · Cache \(formatCache(expertCacheMB()))")
                    .font(.caption)
                    .foregroundStyle(TFTheme.textMuted)
                    .padding(.top, 2)
            }

            switch chat.phase {
            case .idle, .loading:
                HStack(spacing: 10) {
                    ProgressView()
                        .tint(TFTheme.hotpink)
                    Text("Loading model weights...")
                        .font(.subheadline)
                        .foregroundStyle(TFTheme.textSoft)
                }
                .padding(.horizontal, 16).padding(.vertical, 12)
                .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(TFTheme.border, lineWidth: 1))

            case .failed(let why):
                VStack(spacing: 12) {
                    Text(why)
                        .font(.footnote)
                        .foregroundStyle(TFTheme.textSoft)
                        .multilineTextAlignment(.center)
                    Button {
                        chat.load()
                    } label: {
                        Text("Retry")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 22).padding(.vertical, 9)
                            .background(TFTheme.userBubbleGradient, in: Capsule())
                    }
                }
                .padding(16)
                .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Color.red.opacity(0.35), lineWidth: 1))

            case .ready:
                VStack(spacing: 8) {
                    ForEach(starterPrompts, id: \.self) { prompt in
                        Button {
                            chat.send(prompt)
                        } label: {
                            HStack(spacing: 10) {
                                Text(prompt)
                                    .font(.subheadline)
                                    .foregroundStyle(TFTheme.textSoft)
                                    .multilineTextAlignment(.leading)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                Image(systemName: "arrow.up.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(TFTheme.hotpink.opacity(0.85))
                            }
                            .padding(.horizontal, 14).padding(.vertical, 11)
                            .background(TFTheme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(TFTheme.border, lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.top, 4)

            case .generating:
                EmptyView()
            }
        }
    }

    func send() {
        guard chat.phase == .ready else { return }
        chat.send(input)
        input = ""
    }
}

@main struct TFInkling2TestApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}
