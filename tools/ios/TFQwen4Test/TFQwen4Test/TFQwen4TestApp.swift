// Qwen4 on-device chat: load the model folder from Documents (put it there with Finder / Files; the app enables file
// sharing) once, then chat through libtfqwen4.a's session API (Qwen4 chat template with thinking off, streamed
// reply, tok/s and the peak memory footprint). The toolbar menu keeps the fixed greedy check, which verifies the
// engine against the server's reference ids.
import Darwin
import SwiftUI

/// The greedy check's fixed prompt (token 9419) and length match the server's raw greedy reference
/// (zig/tests/qwen4/reference/qwen4_35b_resident_q8_greedy.json, first sequence).
let promptTokens: [UInt32] = [9419]
let newTokens = 32
let contextTokens = 4096
let replyTokens = 512
let referenceIds: [UInt32] = [11, 353, 2688, 4313, 310, 1236, 264, 4145, 1746, 1332, 488, 599, 310, 4066, 383, 264,
                              3037, 310, 1236, 264, 3542, 7538, 13, 353, 599, 279, 1970, 364, 279, 3542, 28055, 11]

func footprint() -> (now: UInt64, peak: UInt64) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return kr == KERN_SUCCESS ? (info.phys_footprint, info.ledger_phys_footprint_peak > 0 ? UInt64(info.ledger_phys_footprint_peak) : info.phys_footprint) : (0, 0)
}

func gib(_ b: UInt64) -> String { String(format: "%.2f GiB", Double(b) / 1073741824.0) }

func errorName(_ s: TFQwen4Stats) -> String {
    withUnsafeBytes(of: s.error_name) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
}

/// Expert cache sizes offered in the menu. The cache is the main speed lever (on the Mac: 64 MB slow, 1 GB 11.4 tok/s,
/// 4 GB 16.6 tok/s) and never changes the output. The engine reads it once at load, so a change applies on next launch.
let expertCacheChoices = [64, 512, 1024, 1536, 2048]
let expertCacheKey = "expertCacheMB"
func expertCacheMB() -> Int {
    let v = UserDefaults.standard.integer(forKey: expertCacheKey)
    return expertCacheChoices.contains(v) ? v : 1024
}

/// The phone profile: int8 resident weights, routed experts, and the chosen expert cache.
func setProfile() {
    setenv("TF_QWEN4_ROUTED", "1", 0)
    setenv("TF_QWEN4_RESIDENT_Q8", "1", 0)
    setenv("TF_QWEN4_EXPERT_CACHE_MB", String(expertCacheMB()), 1)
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
    private let queue = DispatchQueue(label: "tfqwen4.session", qos: .userInitiated)
    private nonisolated(unsafe) var session: OpaquePointer?
    private var box: TurnBox?

    func load() {
        guard phase == .idle || phase.isFailure else { return }
        guard let dir = modelDir() else {
            phase = .failed("No model: copy the Qwen4-35B-A3B-NVFP4 folder (with config.json) into the app's Documents.")
            return
        }
        phase = .loading
        status = "limit \(gib(UInt64(os_proc_available_memory()))) available"
        print("TFQ4 before load: \(status), footprint \(gib(footprint().now)), cache \(expertCacheMB()) MB")
        setProfile()
        queue.async {
            var stats = TFQwen4Stats()
            let s = dir.path.withCString { tf_qwen4_open($0, contextTokens, &stats) }
            let fp = footprint()
            let err = errorName(stats)
            DispatchQueue.main.async {
                self.session = s
                if s == nil {
                    self.phase = .failed("load failed: \(err)")
                } else {
                    self.phase = .ready
                    self.status = String(format: "loaded %@ in %.1f s, peak %@", dir.lastPathComponent, stats.load_seconds, gib(fp.peak))
                    print("TFQ4 " + self.status)
                    // Headless test hook: `devicectl device process launch --console -e '{"TF_QWEN4_AUTOCHAT":"..."}'`
                    // sends one turn on launch and prints the reply and stats to stdout.
                    if let q = ProcessInfo.processInfo.environment["TF_QWEN4_AUTOCHAT"], !q.isEmpty { self.send(q) }
                }
                if s == nil { print("TFQ4 load failed: \(err), peak \(gib(fp.peak)), now \(gib(fp.now)), available after \(gib(UInt64(os_proc_available_memory()))), cache \(expertCacheMB()) MB") }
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
            var stats = TFQwen4Stats()
            let piece: TFQwen4Piece = { user, bytes, len in
                let box = Unmanaged<TurnBox>.fromOpaque(user!).takeUnretainedValue()
                if let bytes, len > 0 {
                    let data = UnsafeRawBufferPointer(start: bytes, count: len)
                    box.deliver(String(decoding: data, as: UTF8.self))
                }
                return box.stop ? 1 : 0
            }
            let rc = text.withCString { tf_qwen4_chat(s, $0, strlen($0), replyTokens, temperature, piece, user, &stats) }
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
                if ProcessInfo.processInfo.environment["TF_QWEN4_AUTOCHAT"] != nil {
                    print("TFQ4 reply: " + (index < self.messages.count ? self.messages[index].text : ""))
                    print("TFQ4 rc \(rc) " + self.status)
                }
            }
        }
    }

    func stop() { box?.stop = true }

    func newChat() {
        guard phase == .ready, let s = session else { return }
        messages = []
        queue.async {
            let rc = tf_qwen4_reset(s)
            DispatchQueue.main.async {
                if rc != 0 { self.phase = .failed("reset failed") }
            }
        }
    }

    /// The old fixed greedy prompt against the server's reference ids. It loads the model itself, so the chat
    /// session is closed first (two copies would not fit) and reloaded after.
    func greedyCheck() {
        guard phase == .ready || phase.isFailure || phase == .idle, let dir = modelDir() else { return }
        checking = true
        checkLines = ["model: \(dir.lastPathComponent)", "limit: \(gib(UInt64(os_proc_available_memory()))) available"]
        let s = session
        session = nil
        phase = .loading
        setProfile()
        queue.async {
            if let s { tf_qwen4_close(s) }
            var stats = TFQwen4Stats()
            var out = [UInt32](repeating: 0, count: newTokens)
            let rc = dir.path.withCString { p in
                tf_qwen4_greedy(p, promptTokens, promptTokens.count, &out, newTokens, contextTokens, &stats)
            }
            let fp = footprint()
            var r: [String] = []
            if rc != 0 { r.append("error: \(errorName(stats))") }
            r.append(String(format: "load %.1f s, prefill %.2f s", stats.load_seconds, stats.prefill_seconds))
            r.append(String(format: "decode %.2f tok/s (%u tokens)", stats.decode_tokens_per_second, stats.generated))
            r.append("peak footprint \(gib(fp.peak)), now \(gib(fp.now))")
            let ids = Array(out.prefix(Int(stats.generated)))
            r.append(ids == referenceIds ? "ids MATCH the server reference" : "ids DIFFER from the server reference")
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

struct Bubble: View {
    let message: ChatMessage
    var body: some View {
        switch message.role {
        case .note:
            Text(message.text).font(.footnote).foregroundStyle(.secondary).frame(maxWidth: .infinity)
        case .user, .assistant:
            let mine = message.role == .user
            HStack {
                if mine { Spacer(minLength: 40) }
                Text(message.text.isEmpty ? "…" : message.text)
                    .textSelection(.enabled)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(mine ? Color.accentColor : Color(.secondarySystemBackground))
                    .foregroundStyle(mine ? Color.white : Color.primary)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                if !mine { Spacer(minLength: 40) }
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

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 8) {
                            ForEach(chat.messages) { Bubble(message: $0).id($0.id) }
                            Color.clear.frame(height: 1).id("end")
                        }.padding(.horizontal).padding(.top, 8)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .onChange(of: chat.messages.last?.text) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                    .onChange(of: chat.messages.count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                }
                .overlay { placeholder }
                Text(chat.status).font(.caption2.monospaced()).foregroundStyle(.secondary).lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal).padding(.vertical, 4)
                HStack(alignment: .bottom, spacing: 8) {
                    TextField("Message", text: $input, axis: .vertical)
                        .lineLimit(1...5)
                        .textFieldStyle(.roundedBorder)
                        .focused($focused)
                        .disabled(chat.phase != .ready)
                        .onSubmit(send)
                    if chat.phase == .generating {
                        Button { chat.stop() } label: { Image(systemName: "stop.circle.fill").font(.title) }
                    } else {
                        Button(action: send) { Image(systemName: "arrow.up.circle.fill").font(.title) }
                            .disabled(chat.phase != .ready || input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }.padding(.horizontal).padding(.bottom, 8)
            }
            .navigationTitle("Qwen4-35B-A3B")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("New chat") { chat.newChat() }.disabled(chat.phase != .ready)
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Menu {
                        Toggle("Sampling (T 0.7)", isOn: $chat.sampling)
                        Picker("Expert cache (next launch)", selection: $cacheMB) {
                            ForEach(expertCacheChoices, id: \.self) { Text($0 >= 1024 ? String(format: "%.1f GB", Double($0) / 1024) : "\($0) MB").tag($0) }
                        }
                        .pickerStyle(.menu)
                        .onChange(of: cacheMB) { _, v in UserDefaults.standard.set(v, forKey: expertCacheKey) }
                        Button("Run greedy check") { showCheck = true; chat.greedyCheck() }
                            .disabled(chat.phase == .generating || chat.phase == .loading)
                        if !chat.checkLines.isEmpty { Button("Last check result") { showCheck = true } }
                    } label: { Image(systemName: "ellipsis.circle") }
                }
            }
            .sheet(isPresented: $showCheck) {
                NavigationStack {
                    ScrollView {
                        Text(chat.checking ? (chat.checkLines + ["running..."]).joined(separator: "\n") : chat.checkLines.joined(separator: "\n"))
                            .font(.system(.footnote, design: .monospaced)).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading).padding()
                    }
                    .navigationTitle("Greedy check").navigationBarTitleDisplayMode(.inline)
                    .toolbar { Button("Done") { showCheck = false } }
                }
            }
        }
        .onAppear { chat.load() }
    }

    @ViewBuilder var placeholder: some View {
        if chat.messages.isEmpty {
            switch chat.phase {
            case .idle, .loading: VStack(spacing: 8) { ProgressView(); Text("Loading model...").foregroundStyle(.secondary) }
            case .failed(let why): VStack(spacing: 8) {
                    Text(why).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    Button("Retry") { chat.load() }
                }.padding()
            case .ready: Text("Say something.").foregroundStyle(.secondary)
            case .generating: EmptyView()
            }
        }
    }

    func send() {
        guard chat.phase == .ready else { return }
        chat.send(input)
        input = ""
    }
}

@main struct TFQwen4TestApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}
