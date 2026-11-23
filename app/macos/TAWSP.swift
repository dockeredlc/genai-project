// TA-WSP.app: a Mac window around the team UI, so nobody has to start it from a terminal.
//
// Opening the app starts the local server (`.venv/bin/tawsp ui`) unless one is already answering on port 8765,
// then shows http://127.0.0.1:8765/. Quit (Cmd-Q, or closing the window) stops the server, however it was started.
// Jobs started from the page run in their own sessions: they keep running after Quit and show up again next time.
// If the server stops while the app is open, the app starts it again.
//
// Built and installed by scripts/make_app.sh, which writes the project folder into Info.plist (TAWSPRepo).
import Cocoa
import WebKit

let port = 8765
let home = URL(string: "http://127.0.0.1:\(port)/")!

final class Box: @unchecked Sendable { var data = Data() }

/// The environment a login shell has. Apps opened from the Dock get a bare PATH, so without this the server could
/// not find claude, docker, git or codex, and would miss keys exported in ~/.zshrc.
func shellEnvironment() -> [String: String] {
    var env = ProcessInfo.processInfo.environment
    var shell = "/bin/zsh"
    if let pw = getpwuid(getuid()), let sh = pw.pointee.pw_shell, !String(cString: sh).isEmpty { shell = String(cString: sh) }
    let mark = "__TAWSP_ENV__"
    let p = Process()
    p.executableURL = URL(fileURLWithPath: shell)
    p.arguments = ["-ilc", "printf %s \(mark); exec /usr/bin/env -0"]
    let out = Pipe()
    p.standardOutput = out
    p.standardError = FileHandle.nullDevice
    p.standardInput = FileHandle.nullDevice
    let box = Box(), done = DispatchSemaphore(value: 0)
    if (try? p.run()) != nil {
        DispatchQueue.global().async { box.data = out.fileHandleForReading.readDataToEndOfFile(); done.signal() }
        if done.wait(timeout: .now() + 10) == .timedOut {
            p.terminate()
        } else {
            let text = String(decoding: box.data, as: UTF8.self)
            if let r = text.range(of: mark, options: .backwards) {
                for item in text[r.upperBound...].split(separator: "\0") {
                    if let eq = item.firstIndex(of: "=") { env[String(item[..<eq])] = String(item[item.index(after: eq)...]) }
                }
            }
        }
    }
    for k in ["PWD", "OLDPWD", "SHLVL", "_"] { env.removeValue(forKey: k) }
    let have = (env["PATH"] ?? "").split(separator: ":").map(String.init)
    let extra = ["/opt/homebrew/bin", "/usr/local/bin", NSHomeDirectory() + "/.local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    env["PATH"] = (have + extra.filter { !have.contains($0) }).joined(separator: ":")
    env["PYTHONUNBUFFERED"] = "1"
    return env
}

func request(_ path: String, post: Bool = false, timeout: TimeInterval = 3) async -> Data? {
    var req = URLRequest(url: home.appendingPathComponent(path))
    req.timeoutInterval = timeout
    req.cachePolicy = .reloadIgnoringLocalCacheData
    if post {
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("1", forHTTPHeaderField: "X-TAWSP")
        req.httpBody = Data("{}".utf8)
    }
    guard let (data, resp) = try? await URLSession.shared.data(for: req),
          (resp as? HTTPURLResponse)?.statusCode == 200 else { return nil }
    return data
}

/// True when the TA-WSP UI server answers on the port.
func ping() async -> Bool {
    guard let data = await request("api/state"),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
    return obj["ui_version"] != nil
}

func esc(_ s: String) -> String {
    s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;")
}

/// The page shown while the server starts, or when it cannot.
func statusPage(_ title: String, _ detail: String, problem: Bool, log: String = "", choose: Bool = false) -> String {
    let buttons = !problem ? "" : """
      <div class="row">\(choose ? #"<button class="primary" onclick="send('choose')">Choose the project folder…</button>"# : #"<button class="primary" onclick="send('retry')">Try again</button>"#)
      \(choose ? "" : #"<button onclick="send('log')">Open the full log</button>"#)</div>
      """
    return """
    <!doctype html><html><head><meta charset="utf-8"><style>
    :root{color-scheme:light dark;--bg:#F5F6FC;--text:#0D1024;--text3:#56607C;--brand:#7C3AED;--panel:#fff;--border:rgba(20,24,60,.14)}
    @media (prefers-color-scheme:dark){:root{--bg:#0A0E1C;--text:#F5F7FD;--text3:#A6AFC6;--brand:#8B5CF6;--panel:rgba(255,255,255,.05);--border:rgba(255,255,255,.13)}}
    html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;-webkit-user-select:text}
    main{min-height:100%;box-sizing:border-box;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;padding:32px;text-align:center}
    .spin{width:34px;height:34px;border-radius:50%;border:3px solid var(--border);border-top-color:var(--brand);animation:r .9s linear infinite}
    @keyframes r{to{transform:rotate(360deg)}}
    h1{font-size:20px;margin:0;font-weight:650}p{margin:0;color:var(--text3);max-width:600px}
    pre{max-width:860px;width:100%;box-sizing:border-box;max-height:42vh;overflow:auto;text-align:left;background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 14px;font:12px/1.45 ui-monospace,Menlo,monospace;color:var(--text);white-space:pre-wrap;margin:4px 0 0}
    .row{display:flex;gap:10px;margin-top:4px}
    button{font:inherit;font-weight:600;padding:8px 16px;border-radius:9px;border:1px solid var(--border);background:var(--panel);color:var(--text);cursor:pointer}
    button.primary{background:var(--brand);border-color:var(--brand);color:#fff}
    </style></head><body><main>
    \(problem ? "" : #"<div class="spin"></div>"#)
    <h1>\(esc(title))</h1>\(detail.isEmpty ? "" : "<p>\(esc(detail))</p>")
    \(log.isEmpty ? "" : "<pre>\(esc(log))</pre>")
    \(buttons)
    </main><script>function send(m){window.webkit.messageHandlers.tawspApp.postMessage(m)}</script></body></html>
    """
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate,
                         WKScriptMessageHandler {
    var window: NSWindow!
    var web: WKWebView!
    var server: Process?
    var logURL: URL?
    var booting = false
    var quitting = false
    var loadFailures = 0

    // MARK: lifecycle
    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        buildWindow()
        NSApp.activate(ignoringOtherApps: true)
        Task { await boot() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationSupportsSecureRestorableState(_ app: NSApplication) -> Bool { true }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag { window.makeKeyAndOrderFront(nil) }
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        quitting = true
        show(status: "Stopping TA-WSP…", detail: "Jobs that are running keep going.")
        Task {
            await stopServer()
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    // MARK: server
    func findRepo() -> URL? {
        var candidates: [String] = []
        if let s = UserDefaults.standard.string(forKey: "repo") { candidates.append(s) }
        if let s = Bundle.main.object(forInfoDictionaryKey: "TAWSPRepo") as? String { candidates.append(s) }
        for c in candidates where FileManager.default.isExecutableFile(atPath: c + "/.venv/bin/tawsp") {
            return URL(fileURLWithPath: c, isDirectory: true)
        }
        return nil
    }

    func boot() async {
        if booting || quitting { return }
        booting = true
        defer { booting = false }
        show(status: "Starting TA-WSP…", detail: "")
        if await ping() { return openUI() }
        guard let repo = findRepo() else {
            return show(problem: "Where is the project folder?",
                        detail: "The app looks for the genai-project folder with its .venv. Choose it, or rebuild the app with scripts/make_app.sh.",
                        choose: true)
        }
        if server?.isRunning != true {
            show(status: "Starting TA-WSP…", detail: "Starting the local server")
            let env = await Task.detached { shellEnvironment() }.value
            if quitting { return }
            do { try launch(repo, env) } catch {
                return show(problem: "The server couldn’t start", detail: error.localizedDescription, log: logTail())
            }
        }
        for _ in 0..<200 {  // up to ~80 s: the first start after a reboot imports PyTorch
            try? await Task.sleep(nanoseconds: 400_000_000)
            if quitting { return }
            if await ping() { return openUI() }
            if server?.isRunning != true {
                if await ping() { return openUI() }
                break
            }
        }
        show(problem: "The server didn’t start", detail: "Its last output is below.", log: logTail())
    }

    func launch(_ repo: URL, _ env: [String: String]) throws {
        let logs = repo.appendingPathComponent("runs/logs", isDirectory: true)
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        let log = logs.appendingPathComponent("ui_app_server.log")
        FileManager.default.createFile(atPath: log.path, contents: Data("[app] \(Date()) starting .venv/bin/tawsp ui\n".utf8))
        logURL = log
        let fh = try FileHandle(forWritingTo: log)
        fh.seekToEndOfFile()
        let p = Process()
        p.executableURL = repo.appendingPathComponent(".venv/bin/tawsp")
        p.arguments = ["ui", "--no-browser", "--port", String(port)]
        p.currentDirectoryURL = repo
        p.environment = env
        p.standardOutput = fh
        p.standardError = fh
        p.standardInput = FileHandle.nullDevice
        p.terminationHandler = { [weak self] _ in Task { @MainActor in self?.serverEnded() } }
        try p.run()
        server = p
    }

    func serverEnded() {
        if !quitting { Task { await boot() } }  // stopped or crashed while the window is open: start it again
    }

    /// Stops the server on the port: ours, one started in a terminal, or one left running in the background.
    func stopServer() async {
        let mine = server  // before the await: a restart may launch a new one meanwhile
        let asked = await request("api/shutdown", post: true) != nil
        if let p = mine, p.isRunning {
            if !asked { p.interrupt() }
            for _ in 0..<40 where p.isRunning { try? await Task.sleep(nanoseconds: 100_000_000) }
            if p.isRunning { p.terminate() }
        } else if asked {
            for _ in 0..<30 { if !(await ping()) { break }; try? await Task.sleep(nanoseconds: 100_000_000) }
        }
    }

    func logTail() -> String {
        guard let u = logURL, let d = try? Data(contentsOf: u) else { return "" }
        return String(decoding: d.suffix(5000), as: UTF8.self)
    }

    // MARK: pages
    func openUI() {
        loadFailures = 0
        web.load(URLRequest(url: home))
    }

    func show(status title: String, detail: String) {
        web.loadHTMLString(statusPage(title, detail, problem: false), baseURL: nil)
    }

    func show(problem title: String, detail: String, log: String = "", choose: Bool = false) {
        web.loadHTMLString(statusPage(title, detail, problem: true, log: log, choose: choose), baseURL: nil)
    }

    func userContentController(_ uc: WKUserContentController, didReceive message: WKScriptMessage) {
        switch message.body as? String {
        case "retry": Task { await boot() }
        case "log": showLog()
        case "choose": chooseRepo()
        default: break
        }
    }

    func chooseRepo() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the genai-project folder (the one with .venv and scripts/)"
        guard panel.runModal() == .OK, let u = panel.url else { return }
        UserDefaults.standard.set(u.path, forKey: "repo")
        Task { await boot() }
    }

    // MARK: web view
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard let u = action.request.url else { return .allow }
        let local = (u.host == "127.0.0.1" || u.host == "localhost") && u.port == port
        if local || ["about", "data", "blob"].contains(u.scheme ?? "") || action.targetFrame?.isMainFrame == false {
            return .allow
        }
        NSWorkspace.shared.open(u)  // links to GitHub, docs and the like open in the browser
        return .cancel
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        if webView.url?.port == port { loadFailures = 0 }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        let e = error as NSError
        if e.code == NSURLErrorCancelled || quitting { return }
        let failing = e.userInfo[NSURLErrorFailingURLErrorKey] as? URL
        guard failing?.port == port else { return }
        loadFailures += 1
        if loadFailures > 4 { return show(problem: "The page didn’t load", detail: e.localizedDescription, log: logTail()) }
        Task {
            try? await Task.sleep(nanoseconds: 800_000_000)
            await boot()
        }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { webView.reload() }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let u = action.request.url { NSWorkspace.shared.open(u) }
        return nil
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo) async {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        a.runModal()
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo) async -> Bool {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        return a.runModal() == .alertFirstButtonReturn
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo) async -> String? {
        let a = NSAlert()
        a.messageText = prompt
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        field.stringValue = defaultText ?? ""
        a.accessoryView = field
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        return a.runModal() == .alertFirstButtonReturn ? field.stringValue : nil
    }

    // MARK: window and menus
    func buildWindow() {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .default()
        cfg.userContentController.add(self, name: "tawspApp")
        web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = self
        web.uiDelegate = self
        if #available(macOS 13.3, *) { web.isInspectable = true }
        let z = UserDefaults.standard.double(forKey: "zoom")
        if z > 0 { web.pageZoom = z }

        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let size = NSSize(width: min(1480, screen.width * 0.92), height: min(960, screen.height * 0.92))
        window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "TA-WSP"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(name: nil) { a in
            a.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? NSColor(srgbRed: 0.04, green: 0.055, blue: 0.11, alpha: 1)
                                                                : NSColor(srgbRed: 0.96, green: 0.965, blue: 0.99, alpha: 1)
        }
        window.minSize = NSSize(width: 760, height: 520)
        window.tabbingMode = .disallowed
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = web
        window.center()
        window.setFrameAutosaveName("TAWSPMain")
        window.makeKeyAndOrderFront(nil)
    }

    @discardableResult
    func add(_ menu: NSMenu, _ title: String, _ action: Selector?, _ key: String = "",
             _ mods: NSEvent.ModifierFlags = .command, mine: Bool = false) -> NSMenuItem {
        let item = menu.addItem(withTitle: title, action: action, keyEquivalent: key)
        item.keyEquivalentModifierMask = mods
        if mine { item.target = self }
        return item
    }

    func buildMenu() {
        let bar = NSMenu()
        func top(_ title: String) -> NSMenu {
            let item = NSMenuItem()
            let menu = NSMenu(title: title)
            item.submenu = menu
            bar.addItem(item)
            return menu
        }
        let app = top("TA-WSP")
        add(app, "About TA-WSP", #selector(NSApplication.orderFrontStandardAboutPanel(_:)))
        app.addItem(.separator())
        add(app, "Restart the Server", #selector(restartServer), mine: true)
        app.addItem(.separator())
        add(app, "Hide TA-WSP", #selector(NSApplication.hide(_:)), "h")
        add(app, "Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option])
        add(app, "Show All", #selector(NSApplication.unhideAllApplications(_:)))
        app.addItem(.separator())
        add(app, "Quit TA-WSP", #selector(NSApplication.terminate(_:)), "q")

        let edit = top("Edit")
        add(edit, "Undo", Selector(("undo:")), "z")
        add(edit, "Redo", Selector(("redo:")), "z", [.command, .shift])
        edit.addItem(.separator())
        add(edit, "Cut", #selector(NSText.cut(_:)), "x")
        add(edit, "Copy", #selector(NSText.copy(_:)), "c")
        add(edit, "Paste", #selector(NSText.paste(_:)), "v")
        add(edit, "Select All", #selector(NSText.selectAll(_:)), "a")

        let view = top("View")
        add(view, "Reload", #selector(reload), "r", mine: true)
        view.addItem(.separator())
        add(view, "Actual Size", #selector(zoomReset), "0", mine: true)
        add(view, "Zoom In", #selector(zoomIn), "=", mine: true)
        add(view, "Zoom Out", #selector(zoomOut), "-", mine: true)
        view.addItem(.separator())
        add(view, "Open in Browser", #selector(openInBrowser), "b", [.command, .shift], mine: true)
        add(view, "Show Server Log", #selector(showLog), "l", [.command, .shift], mine: true)
        view.addItem(.separator())
        add(view, "Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control])

        let win = top("Window")
        add(win, "Minimize", #selector(NSWindow.performMiniaturize(_:)), "m")
        add(win, "Zoom", #selector(NSWindow.performZoom(_:)))
        add(win, "Close", #selector(NSWindow.performClose(_:)), "w")
        NSApp.windowsMenu = win
        NSApp.mainMenu = bar
    }

    @objc func reload() {
        if web.url?.port == port { web.reload() } else { Task { await boot() } }
    }

    @objc func restartServer() {
        Task {
            show(status: "Restarting the server…", detail: "Jobs that are running keep going.")
            await stopServer()
            await boot()
        }
    }

    func setZoom(_ z: Double) {
        web.pageZoom = max(0.5, min(2.0, z))
        UserDefaults.standard.set(web.pageZoom, forKey: "zoom")
    }
    @objc func zoomReset() { setZoom(1) }
    @objc func zoomIn() { setZoom(web.pageZoom + 0.1) }
    @objc func zoomOut() { setZoom(web.pageZoom - 0.1) }

    @objc func openInBrowser() {
        NSWorkspace.shared.open(web.url?.port == port ? web.url! : home)
    }

    @objc func showLog() {
        let u = logURL ?? findRepo()?.appendingPathComponent("runs/logs/ui_app_server.log")
        if let u, FileManager.default.fileExists(atPath: u.path) { NSWorkspace.shared.open(u) } else { NSSound.beep() }
    }
}

let delegate = AppDelegate()
NSApplication.shared.delegate = delegate
NSApplication.shared.setActivationPolicy(.regular)
NSApplication.shared.run()
