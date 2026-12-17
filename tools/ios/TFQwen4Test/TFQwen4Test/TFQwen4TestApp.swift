// Qwen4 on-device chat: load the model folder from Documents (put it there with Finder / Files; the app enables file
// sharing) once, then chat through libtfqwen4.a's session API (Qwen4 chat template with thinking off, streamed
// reply, tok/s and the peak memory footprint). The toolbar menu keeps the fixed greedy check, which verifies the
// engine against the server's reference ids.
import Darwin
import SwiftUI
import UIKit

/// The greedy check's fixed prompt (token 9419) and length match the server's raw greedy reference
/// (zig/tests/qwen4/reference/qwen4_35b_resident_q8_greedy.json, first sequence).
let promptTokens: [UInt32] = [9419]
let newTokens = 32
let contextTokens = 4096
let replyTokens = Int(ProcessInfo.processInfo.environment["TF_QWEN4_REPLY_TOKENS"] ?? "") ?? 512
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

let launchTime = Date()

/// The battery as the run script reads it: "LEVEL state STATE charging 0|1". LEVEL is UIDevice.batteryLevel (0 to 1,
/// iOS reports it in 5% steps; -1 when unknown), STATE UIDevice.BatteryState's raw value (0 unknown, 1 unplugged,
/// 2 charging, 3 full), charging 1 when plugged in (charging or full). Turns battery monitoring on. UIDevice is read
/// on the main thread (the headless runs call this from a background queue).
func batteryText() -> String {
    if !Thread.isMainThread { return DispatchQueue.main.sync { batteryText() } }
    return MainActor.assumeIsolated {
        let d = UIDevice.current
        if !d.isBatteryMonitoringEnabled { d.isBatteryMonitoringEnabled = true }
        let state = d.batteryState
        return String(format: "%.2f state %d charging %d", d.batteryLevel, state.rawValue, (state == .charging || state == .full) ? 1 : 0)
    }
}

/// Prints each app lifecycle, lock, power and thermal change with its time since launch, so a speed change in a
/// headless run can be matched against what iOS did to the app at that moment.
func watchLifecycle() {
    let names: [(Notification.Name, String)] = [
        (UIApplication.willResignActiveNotification, "resign_active"),
        (UIApplication.didEnterBackgroundNotification, "background"),
        (UIApplication.didBecomeActiveNotification, "active"),
        (UIApplication.protectedDataWillBecomeUnavailableNotification, "device_locking"),
        (UIScreen.brightnessDidChangeNotification, "brightness"),
        (ProcessInfo.thermalStateDidChangeNotification, "thermal"),
        (Notification.Name.NSProcessInfoPowerStateDidChange, "power_state"),
        (UIDevice.batteryStateDidChangeNotification, "battery_state"),
    ]
    for (name, label) in names {
        NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { _ in
            let p = ProcessInfo.processInfo
            print(String(format: "TFQ4 event %@ at %.1f s thermal %d low_power %d battery %@", label, Date().timeIntervalSince(launchTime), p.thermalState.rawValue, p.isLowPowerModeEnabled ? 1 : 0, batteryText()))
        }
    }
}

func errorName(_ s: TFQwen4Stats) -> String {
    withUnsafeBytes(of: s.error_name) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
}

/// Expert cache sizes offered in the menu. The cache never changes the output; the engine reads it once at load, so a
/// change applies on next launch. Without the increased-memory entitlement (iPhone 16 Pro Max: a 3.28 GiB limit) the
/// rest of the engine peaks at ~2.82 GiB, so a few hundred MB is all that fits, and below ~1 GB the cache buys little:
/// a token routes 320 experts (540 MB), so a smaller cache keeps almost nothing from one token to the next (measured
/// 64 / 128 / 192 / 256 / 320 / 384 MB: 2.3-2.4 tok/s each, peak 2.88 / 2.94 / 3.00 / 3.06 / 3.12 / 3.19 GiB).
let expertCacheChoices = [64, 128, 192, 256, 320, 384, 512, 1024, 1536, 2048, 3072, 3584, 4096, 4608]
let expertCacheKey = "expertCacheMB"
let expertCacheDefaultMB = 256
/// What the rest of the engine needs besides the cache at a full 4096-token context, plus a margin (MB). Measured on
/// a Mac (Fast mode, resident matrices mapped from tf-resident-q4.bin, 4034-token context): 819 MB steady, 1045 MB
/// at the peak of a 3601-token prefill, the process's 33 MB before the load included; 1700 leaves ~650 MB for what
/// the phone adds (was 3060 while the resident 4-bit matrices were copied). TF_QWEN4_ENGINE_NEED_MB overrides it
/// (a test of a larger cache than the default margin allows).
let engineNeedDefaultMB = 1700
let engineNeedMB = Int(ProcessInfo.processInfo.environment["TF_QWEN4_ENGINE_NEED_MB"] ?? "") ?? engineNeedDefaultMB
/// The chosen size (any positive value; a launch argument `-expertCacheMB N` sets it for measurements), capped to what
/// the process limit leaves: a size that does not fit is jetsam-killed in the first reply.
func expertCacheMB() -> Int {
    let v = UserDefaults.standard.integer(forKey: expertCacheKey)
    let want = v > 0 ? v : expertCacheDefaultMB
    let available = Int(os_proc_available_memory() / 1048576)
    guard available > 0 else { return want }
    let fits = max(64, (available - engineNeedMB) / 64 * 64)
    return min(want, fits)
}

/// The phone profile: int8 resident weights, routed experts, and the chosen expert cache.
func setProfile() {
    setenv("TF_QWEN4_ROUTED", "1", 0)
    setenv("TF_QWEN4_RESIDENT_Q8", "1", 0)
    // The resident 8/4-bit matrices from tf-resident-q8.bin / tf-resident-q4.bin beside the checkpoint (written on
    // the first load if missing or stale), wrapped no-copy over a read-only mapping: clean file pages that jetsam
    // does not count, instead of ~1.2 GB (4-bit) of copies in the footprint. Same codes, same output ids.
    setenv("TF_QWEN4_RESIDENT_Q8_FILE", "1", 0)
    // At phone flash speed (~2.2 GB/s) reading ahead the 4 best predicted next-layer experts fits in one layer's
    // GPU time; all 8 (the engine default) overruns it (iPhone 16 Pro Max: 2.1 / 2.3 / 2.6 / 2.5 / 2.4 tok/s for 0/2/4/6/8).
    setenv("TF_QWEN4_EXPERT_FORECAST", "4", 0)
    // The 2-bit expert cache (fast mode, not exact) stays off unless the launch environment sets it to 1.
    setenv("TF_QWEN4_EXPERT_Q2", "0", 0)
    setenv("TF_QWEN4_EXPERT_CACHE_MB", String(expertCacheMB()), 1)
}

/// Headless runs refuse to start at this thermal state or above (TF_QWEN4_STOP_THERMAL, default 3 = critical).
func thermalStop() -> Int { Int(ProcessInfo.processInfo.environment["TF_QWEN4_STOP_THERMAL"] ?? "") ?? 3 }

/// A headless launch (TF_QWEN4_AUTOCHAT, TF_QWEN4_AUTOGREEDY, TF_QWEN4_AUTOFLASH or TF_QWEN4_AUTOGEMV) prints the thermal state before it loads anything
/// and exits with status 3 at or above thermalStop(), so a run script can stop there (tools/ios/q2_phone_ab.sh).
func headlessThermalGate() {
    let env = ProcessInfo.processInfo.environment
    guard env["TF_QWEN4_AUTOCHAT"] != nil || env["TF_QWEN4_AUTOGREEDY"] != nil || env["TF_QWEN4_AUTOFLASH"] != nil || env["TF_QWEN4_AUTOGEMV"] != nil else { return }
    // The engine's own lines (QWEN4_EXPERT_CACHE totals and the like) go to stderr: send them where stdout goes, so
    // `devicectl ... --console` shows both, in order.
    setvbuf(stdout, nil, _IOLBF, 0)
    dup2(STDOUT_FILENO, STDERR_FILENO)
    let t = ProcessInfo.processInfo.thermalState.rawValue
    print("TFQ4 thermal_start \(t) stop_at \(thermalStop()) q2 \(env["TF_QWEN4_EXPERT_Q2"] ?? "0")")
    print("TFQ4 battery_start \(batteryText()) low_power \(ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0)")
    if t >= thermalStop() {
        print("TFQ4 thermal_stop: thermal \(t), not running")
        fflush(stdout)
        exit(3)
    }
}

/// TF_QWEN4_FORCED_IDS without a slash names a file in the app bundle (forced400.bin: 400 ids for teacher forcing).
func resolveForcedIds() {
    guard let v = ProcessInfo.processInfo.environment["TF_QWEN4_FORCED_IDS"], !v.isEmpty, !v.contains("/") else { return }
    if let p = Bundle.main.path(forResource: v, ofType: nil) { setenv("TF_QWEN4_FORCED_IDS", p, 1) }
}

/// Headless flash read test: `TF_QWEN4_AUTOFLASH=1` reads every routed expert through the expert cache's reader
/// pool with no model load and no GPU work (tf_qwen4_flash_bench: a cold pass, the same bytes again, a shuffled
/// pass), prints the QWEN4_FLASH lines and the thermal state, and exits.
func autoFlash(_ dir: URL) {
    DispatchQueue.global(qos: .userInitiated).async {
        var stats = TFQwen4Stats()
        let rc = dir.path.withCString { tf_qwen4_flash_bench($0, &stats) }
        if rc != 0 { print("TFQ4 autoflash error: \(errorName(stats))") }
        print("TFQ4 battery_end \(batteryText()) low_power \(ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0)")
        print("TFQ4 autoflash rc \(rc) peak \(gib(footprint().peak)) thermal_end \(ProcessInfo.processInfo.thermalState.rawValue)")
        fflush(stdout)
        fflush(stderr)
        exit(rc == 0 ? 0 : 1)
    }
}

/// Headless 4-bit GEMV test: `TF_QWEN4_AUTOGEMV=1` runs tf_qwen4_gemv_bench (no model load: the lane-per-group
/// kernels checked bit for bit, then the GEMV4 timing lines), prints the thermal state and the battery, and exits.
func autoGemv() {
    DispatchQueue.global(qos: .userInitiated).async {
        var stats = TFQwen4Stats()
        let rc = tf_qwen4_gemv_bench(&stats)
        if rc != 0 { print("TFQ4 autogemv error: \(errorName(stats))") }
        print("TFQ4 battery_end \(batteryText()) low_power \(ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0)")
        print("TFQ4 autogemv rc \(rc) peak \(gib(footprint().peak)) thermal_end \(ProcessInfo.processInfo.thermalState.rawValue)")
        fflush(stdout)
        fflush(stderr)
        exit(rc == 0 ? 0 : 1)
    }
}

/// Headless decode check: `TF_QWEN4_AUTOGREEDY=N` runs tf_qwen4_greedy for N tokens after prompt [9419] (teacher
/// forced when TF_QWEN4_FORCED_IDS is set), prints the speed, the peak footprint, the thermal state and the ids, closes
/// (the expert cache prints its totals) and exits. No chat session is opened, so only one model copy is loaded.
func autoGreedy(_ dir: URL, _ n: Int) {
    resolveForcedIds()
    print("TFQ4 autogreedy n \(n) forced \(ProcessInfo.processInfo.environment["TF_QWEN4_FORCED_IDS"] ?? "none") cache \(expertCacheMB()) MB")
    DispatchQueue.global(qos: .userInitiated).async {
        var stats = TFQwen4Stats()
        var out = [UInt32](repeating: 0, count: n)
        let rc = dir.path.withCString { p in tf_qwen4_greedy(p, promptTokens, promptTokens.count, &out, n, contextTokens, &stats) }
        let fp = footprint()
        if rc != 0 { print("TFQ4 autogreedy error: \(errorName(stats))") }
        print(String(format: "TFQ4 autogreedy rc %d load %.1f s prefill %.2f s decode %.2f tok/s (%u tokens, %.2f s) peak %@ now %@ thermal_end %d",
                     rc, stats.load_seconds, stats.prefill_seconds, stats.decode_tokens_per_second, stats.generated,
                     stats.decode_seconds, gib(fp.peak), gib(fp.now), ProcessInfo.processInfo.thermalState.rawValue))
        print("TFQ4 autogreedy peak_bytes \(fp.peak)")
        print("TFQ4 battery_end \(batteryText()) low_power \(ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0)")
        print("TFQ4 autogreedy ids " + out.prefix(Int(stats.generated)).map(String.init).joined(separator: " "))
        fflush(stdout)
        fflush(stderr)
        exit(rc == 0 ? 0 : 1)
    }
}

func modelDir() -> URL? {
    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    if FileManager.default.fileExists(atPath: docs.appendingPathComponent("config.json").path) { return docs }
    let kids = (try? FileManager.default.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
    if let q = kids.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("qwen4") && FileManager.default.fileExists(atPath: $0.appendingPathComponent("config.json").path) }) {
        return q
    }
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
        // The screen stays on while the model loads and answers (TF_QWEN4_KEEP_AWAKE=0 leaves the idle timer alone).
        let keepAwake = ProcessInfo.processInfo.environment["TF_QWEN4_KEEP_AWAKE"] != "0"
        UIApplication.shared.isIdleTimerDisabled = keepAwake
        watchLifecycle()
        print("TFQ4 keep_awake=\(keepAwake ? 1 : 0) low_power=\(ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0) battery=\(batteryText()) app_state=\(UIApplication.shared.applicationState.rawValue) brightness=\(UIScreen.main.brightness)")
        status = "limit \(gib(UInt64(os_proc_available_memory()))) available"
        print("TFQ4 before load: \(status) (\(os_proc_available_memory() / 1048576) MB), footprint \(gib(footprint().now)), cache \(expertCacheMB()) MB, engine_need \(engineNeedMB) MB, thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
        headlessThermalGate()
        setProfile()
        if ProcessInfo.processInfo.environment["TF_QWEN4_AUTOGEMV"] == "1" {
            status = "headless 4-bit GEMV test"
            autoGemv()
            return
        }
        if ProcessInfo.processInfo.environment["TF_QWEN4_AUTOFLASH"] == "1" {
            status = "headless flash read test"
            autoFlash(dir)
            return
        }
        if let raw = ProcessInfo.processInfo.environment["TF_QWEN4_AUTOGREEDY"], let n = Int(raw), n > 0 {
            status = "headless greedy check, \(n) tokens"
            autoGreedy(dir, n)
            return
        }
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
                    // Turns separated by "||" are sent one after another, each when the previous reply ends.
                    if let q = ProcessInfo.processInfo.environment["TF_QWEN4_AUTOCHAT"], !q.isEmpty {
                        var turns = q.components(separatedBy: "||")
                        let first = turns.removeFirst()
                        self.pendingTurns = turns
                        self.send(first)
                    }
                }
                if s == nil { print("TFQ4 load failed: \(err), peak \(gib(fp.peak)), now \(gib(fp.now)), available after \(gib(UInt64(os_proc_available_memory()))), cache \(expertCacheMB()) MB") }
            }
        }
    }

    var pendingTurns: [String] = []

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
                if ProcessInfo.processInfo.environment["TF_QWEN4_AUTOCHAT"] != nil, !self.pendingTurns.isEmpty {
                    print("TFQ4 reply: " + (index < self.messages.count ? self.messages[index].text : ""))
                    print("TFQ4 rc \(rc) " + self.status + " · thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
                    let next = self.pendingTurns.removeFirst()
                    print("TFQ4 next turn: " + next)
                    self.send(next)
                } else if ProcessInfo.processInfo.environment["TF_QWEN4_AUTOCHAT"] != nil {
                    print("TFQ4 reply: " + (index < self.messages.count ? self.messages[index].text : ""))
                    print("TFQ4 battery_end \(batteryText()) low_power \(ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0)")
                    print("TFQ4 rc \(rc) " + self.status + " · thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
                    print("TFQ4 end: app_state=\(UIApplication.shared.applicationState.rawValue) brightness=\(UIScreen.main.brightness) at \(String(format: "%.1f", Date().timeIntervalSince(launchTime))) s")
                    print("TFQ4 after turn: footprint \(gib(fp.now)), available \(gib(UInt64(os_proc_available_memory())))")
                    // The headless run ends here: close (the expert cache prints its totals) and exit.
                    self.session = nil
                    self.queue.async {
                        tf_qwen4_close(s)
                        fflush(stdout)
                        exit(0)
                    }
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
                        Text("Qwen4-35B-A3B")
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
                        .modifier(FollowEnd(proxy: proxy, count: chat.messages.count))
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
                        Text("Qwen4-35B-A3B")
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
            TextField("Message Qwen4...", text: $input, axis: .vertical)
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
                Text("Qwen4-35B-A3B")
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

                Text("On-device 35B MoE · Q8 + NVFP4 · Cache \(formatCache(expertCacheMB()))")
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

@main struct TFQwen4TestApp: App {
    /// The process limit at launch (LSSupportsGameMode may raise it on iOS 27.2), before anything is loaded.
    init() {
        print("TFQ4 launch: limit \(gib(UInt64(os_proc_available_memory()))) available (\(os_proc_available_memory() / 1048576) MB), footprint \(gib(footprint().now)), engine_need \(engineNeedMB) MB, game_mode_key \(Bundle.main.object(forInfoDictionaryKey: "LSSupportsGameMode") as? Bool ?? false)")
    }
    var body: some Scene { WindowGroup { ContentView() } }
}


/// Keeps the newest text in view while a reply streams, without a jump per token: it scrolls only when the content
/// grows taller (a new line), and stops following while the reader scrolls up; a new message follows again.
/// Same logic as LocalFrontier 0.5 (FollowEndByGeometry). iOS 17 falls back to one scroll per new line.
private struct FollowEnd: ViewModifier {
    let proxy: ScrollViewProxy
    let count: Int
    func body(content: Content) -> some View {
        if #available(iOS 18.0, *) {
            content.modifier(FollowEndByGeometry(proxy: proxy, count: count))
        } else {
            content.onChange(of: count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
        }
    }
}

@available(iOS 18.0, *)
private struct FollowEndByGeometry: ViewModifier {
    let proxy: ScrollViewProxy
    let count: Int
    @State private var overflows = false
    @State private var following = true
    @State private var atEnd = true
    @State private var dragging = false
    private struct Extent: Equatable { var height: CGFloat; var overflows: Bool; var atEnd: Bool }
    func body(content: Content) -> some View {
        content.onScrollGeometryChange(for: Extent.self) { g in
            let end = g.contentSize.height + g.contentInsets.bottom
            return Extent(height: g.contentSize.height,
                          overflows: end + g.contentInsets.top > g.containerSize.height,
                          atEnd: g.contentOffset.y + g.containerSize.height >= end - 40)
        } action: { before, now in
            overflows = now.overflows
            atEnd = now.atEnd
            if dragging { following = now.atEnd || !now.overflows; return }
            if following, now.overflows, now.height > before.height {
                proxy.scrollTo("end", anchor: .bottom)
            }
        }
        .onScrollPhaseChange { _, phase in
            dragging = phase == .interacting || phase == .decelerating
            if !dragging { following = atEnd || !overflows }
        }
        .onChange(of: count) { _, _ in
            following = true
            if overflows { proxy.scrollTo("end", anchor: .bottom) }
        }
    }
}
