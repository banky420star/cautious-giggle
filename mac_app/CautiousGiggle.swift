// Cautious Giggle: the stand-alone Mac control panel.
//
// One native window with the live dashboard built in (no browser needed), and a toolbar to see and control the
// trading bot: a status light (running / stopped, demo / live account), Start bot, Stop bot, Reload, Logs,
// Project folder. Opening the app never starts trading by itself: Start bot asks first.
//
// The app runs the project where it lives on disk (CGProjectRoot in Info.plist, else the folder you pick once).
// It starts the dashboard server (tools/web_dashboard.py on 127.0.0.1:8788) when it isn't already up, and stops
// it again on quit only if the app started it. The bot keeps running after you quit (it is a background service);
// open positions always keep their broker-side stop and target.
//
// Build: mac_app/build.sh  (swiftc, no Xcode project)
import AppKit
import WebKit

let PORT = 8788
let DASH_URL = URL(string: "http://127.0.0.1:\(PORT)/")!

final class Project {
    static let defaultsKey = "ProjectRoot"
    var root: URL

    init?(root: URL) {
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("Python/Server_AGI.py").path) else { return nil }
        self.root = root
    }

    static func find() -> Project? {
        var candidates: [String] = []
        if let s = UserDefaults.standard.string(forKey: defaultsKey) { candidates.append(s) }
        if let s = Bundle.main.object(forInfoDictionaryKey: "CGProjectRoot") as? String { candidates.append(s) }
        candidates.append(NSString(string: "~/.config/cautious-giggle/root").expandingTildeInPath)
        for c in candidates {
            var path = c
            if c.hasSuffix("/root"), let s = try? String(contentsOfFile: c, encoding: .utf8) {
                path = s.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if let p = Project(root: URL(fileURLWithPath: path)) { return p }
        }
        return nil
    }

    func path(_ rel: String) -> String { root.appendingPathComponent(rel).path }

    var profile: String {
        let p = (try? String(contentsOfFile: NSString(string: "~/.exness/active").expandingTildeInPath, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "demo"
        return p == "live" ? "live" : "demo"
    }

    /// The bot is running when the pid in its lock file is a live Server_AGI process.
    var botRunning: Bool {
        guard let s = try? String(contentsOfFile: path(".tmp/server_agi.lock"), encoding: .utf8),
              let pid = Int32(s.trimmingCharacters(in: .whitespacesAndNewlines)), pid > 0, kill(pid, 0) == 0 else { return false }
        let out = Project.run("/bin/ps", ["-o", "command=", "-p", String(pid)])
        return out.contains("Server_AGI")
    }

    @discardableResult
    static func run(_ exe: String, _ args: [String], cwd: String? = nil) -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        if let cwd = cwd { p.currentDirectoryURL = URL(fileURLWithPath: cwd) }
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        do { try p.run() } catch { return "" }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(data: data, encoding: .utf8) ?? ""
    }

    /// Runs one of the project's own scripts (scripts/mac/...) in a login shell; returns its output.
    /// The script runs in a session of its own (setsid), so the bot it starts keeps running when this app quits,
    /// crashes or is force-quit (2026-11-29: a bot started from the app stopped when the app closed).
    func script(_ rel: String) -> String {
        let py = FileManager.default.isExecutableFile(atPath: path(".venv/bin/python")) ? path(".venv/bin/python") : "/usr/bin/python3"
        return Project.run(py, ["-c", "import os,sys; os.setsid(); os.execvp('/bin/zsh', ['/bin/zsh', '-l', sys.argv[1]])",
                                path(rel)], cwd: root.path)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSToolbarDelegate, WKNavigationDelegate, WKUIDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var project: Project!
    var server: Process?
    var statusDot = NSTextField(labelWithString: "●")
    var statusText = NSTextField(labelWithString: "Checking…")
    var timer: Timer?
    var startItem: NSToolbarItem?
    var stopItem: NSToolbarItem?
    var busy = false

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        guard let p = Project.find() ?? chooseProject() else { NSApp.terminate(nil); return }
        project = p
        buildWindow()
        showMessage("Starting the dashboard…", detail: "The first start after a reboot loads the models and can take a minute.<br><br>If macOS asks to let Cautious Giggle access files on a removable volume, click <b>Allow</b>: the bot lives on your external drive.")
        DispatchQueue.global().async { self.ensureServer() }
        refreshStatus()
        timer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in self?.refreshStatus() }
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ note: Notification) {
        server?.terminate()                                   // only the server this app started
    }

    // MARK: project folder
    func chooseProject() -> Project? {
        let a = NSAlert()
        a.messageText = "Where is the Cautious Giggle folder?"
        a.informativeText = "The app runs the bot from its project folder. If it lives on an external drive, plug the drive in first, then choose the folder."
        a.addButton(withTitle: "Choose Folder…")
        a.addButton(withTitle: "Quit")
        while a.runModal() == .alertFirstButtonReturn {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.prompt = "Use This Folder"
            if panel.runModal() == .OK, let url = panel.url {
                if let p = Project(root: url) {
                    UserDefaults.standard.set(url.path, forKey: Project.defaultsKey)
                    return p
                }
                a.informativeText = "That folder doesn't hold the bot (no Python/Server_AGI.py). Choose the cautious-giggle folder."
            }
        }
        return nil
    }

    // MARK: window
    func buildWindow() {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .default()
        web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.allowsBackForwardNavigationGestures = true
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1440, height: 920),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = "Cautious Giggle"
        window.minSize = NSSize(width: 820, height: 560)
        window.contentView = web
        window.setFrameAutosaveName("CautiousGiggleMain")
        if !window.setFrameUsingName("CautiousGiggleMain") { window.center() }
        let tb = NSToolbar(identifier: "main")
        tb.delegate = self
        tb.displayMode = .iconAndLabel
        window.toolbar = tb
        window.toolbarStyle = .unified
        window.makeKeyAndOrderFront(nil)
    }

    func showMessage(_ title: String, detail: String) {
        let html = """
        <html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
        background:#0b1d26;color:#e8f4f2;font:15px -apple-system,system-ui">
        <div style="text-align:center;max-width:520px;padding:24px">
        <div style="font-size:22px;font-weight:600;margin-bottom:10px">\(title)</div>
        <div style="opacity:.75;line-height:1.5">\(detail)</div></div></body></html>
        """
        web.loadHTMLString(html, baseURL: nil)
    }

    // MARK: dashboard server
    func serverUp() -> Bool {
        var req = URLRequest(url: DASH_URL.appendingPathComponent("api/prices"))
        req.timeoutInterval = 2
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            ok = ((resp as? HTTPURLResponse)?.statusCode ?? 0) > 0
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 3)
        return ok
    }

    func ensureServer() {
        if !serverUp() {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/zsh")
            let r = project.root.path
            p.arguments = ["-c", "cd \"\(r)\" && source scripts/mac/account_env.sh >/dev/null 2>&1; export PYTHONPATH=\"\(r)\"; "
                           + "mkdir -p logs; exec .venv/bin/python tools/web_dashboard.py --port \(PORT) >> logs/web_dashboard.log 2>&1"]
            p.currentDirectoryURL = project.root
            do { try p.run(); server = p } catch {
                DispatchQueue.main.async { self.showMessage("The dashboard didn't start", detail: "\(error.localizedDescription)") }
                return
            }
            var up = false
            for _ in 0..<360 {                                    // first start loads the models: up to 3 minutes
                if serverUp() { up = true; break }
                if !(server?.isRunning ?? false) { break }      // it exited (e.g. port taken): stop waiting
                Thread.sleep(forTimeInterval: 0.5)
            }
            if !up {
                DispatchQueue.main.async {
                    self.showMessage("The dashboard didn't start",
                                     detail: "See logs/web_dashboard.log in the project folder. If this is a new Mac, run Set Up first.")
                }
                return
            }
        }
        DispatchQueue.main.async { self.web.load(URLRequest(url: DASH_URL)) }
    }

    // open links that leave the dashboard in the normal browser
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if let u = action.request.url, let host = u.host, host != "127.0.0.1", host != "localhost",
           u.scheme == "http" || u.scheme == "https" {
            NSWorkspace.shared.open(u)
            return decisionHandler(.cancel)
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let u = action.request.url { NSWorkspace.shared.open(u) }
        return nil
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let a = NSAlert(); a.messageText = message; a.runModal(); completionHandler()
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let a = NSAlert(); a.messageText = message; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel")
        completionHandler(a.runModal() == .alertFirstButtonReturn)
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
        let a = NSAlert(); a.messageText = prompt
        let f = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24)); f.stringValue = defaultText ?? ""
        a.accessoryView = f; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel")
        completionHandler(a.runModal() == .alertFirstButtonReturn ? f.stringValue : nil)
    }

    // MARK: bot status and control
    func refreshStatus() {
        guard let project = project, !busy else { return }
        DispatchQueue.global().async {
            let running = project.botRunning
            let prof = project.profile
            DispatchQueue.main.async {
                self.statusDot.textColor = running ? .systemGreen : .systemGray
                self.statusText.stringValue = (running ? "Bot running" : "Bot stopped") + " · \(prof) account"
                self.statusText.textColor = prof == "live" && running ? .systemOrange : .labelColor
                self.startItem?.isEnabled = !running
                self.stopItem?.isEnabled = running
            }
        }
    }

    @objc func startBot(_ sender: Any?) {
        let a = NSAlert()
        a.messageText = "Start the trading bot?"
        a.informativeText = "It will trade the \(project.profile.uppercased()) account with the settings in config.yaml, and keeps running after you quit this app."
        a.addButton(withTitle: "Start Bot")
        a.addButton(withTitle: "Cancel")
        if project.profile == "live" { a.alertStyle = .critical }
        guard a.runModal() == .alertFirstButtonReturn else { return }
        runControl("scripts/mac/start_bot.sh", busyText: "Starting the bot…")
    }

    @objc func stopBot(_ sender: Any?) {
        let a = NSAlert()
        a.messageText = "Stop the trading bot?"
        a.informativeText = "Open positions stay open with their stop and target at the broker."
        a.addButton(withTitle: "Stop Bot")
        a.addButton(withTitle: "Cancel")
        guard a.runModal() == .alertFirstButtonReturn else { return }
        runControl("scripts/mac/stop_bot.sh", busyText: "Stopping the bot…")
    }

    func runControl(_ script: String, busyText: String) {
        busy = true
        statusText.stringValue = busyText
        startItem?.isEnabled = false
        stopItem?.isEnabled = false
        DispatchQueue.global().async {
            _ = self.project.script(script)
            Thread.sleep(forTimeInterval: 4)
            DispatchQueue.main.async { self.busy = false; self.refreshStatus() }
        }
    }

    @objc func reload(_ sender: Any?) {
        DispatchQueue.global().async { self.ensureServer() }
    }

    @objc func openLogs(_ sender: Any?) { NSWorkspace.shared.open(project.root.appendingPathComponent("logs")) }
    @objc func openFolder(_ sender: Any?) { NSWorkspace.shared.open(project.root) }
    @objc func openSetup(_ sender: Any?) {
        NSWorkspace.shared.open(project.root.appendingPathComponent("scripts/mac/setup.command"))
    }
    @objc func changeFolder(_ sender: Any?) {
        if let p = chooseProject() { project = p; reload(nil); refreshStatus() }
    }

    // MARK: toolbar
    let ids: [NSToolbarItem.Identifier] = [.init("status"), .flexibleSpace, .init("start"), .init("stop"),
                                           .init("reload"), .init("logs"), .init("folder")]

    func toolbarDefaultItemIdentifiers(_ t: NSToolbar) -> [NSToolbarItem.Identifier] { ids }
    func toolbarAllowedItemIdentifiers(_ t: NSToolbar) -> [NSToolbarItem.Identifier] { ids }

    func toolbar(_ t: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        let item = NSToolbarItem(itemIdentifier: id)
        func button(_ label: String, _ symbol: String, _ action: Selector) -> NSToolbarItem {
            item.label = label
            item.paletteLabel = label
            item.toolTip = label
            item.image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
            item.target = self
            item.action = action
            item.isBordered = true
            return item
        }
        switch id.rawValue {
        case "status":
            statusDot.font = .systemFont(ofSize: 14)
            statusText.font = .systemFont(ofSize: 13, weight: .medium)
            let stack = NSStackView(views: [statusDot, statusText])
            stack.spacing = 6
            item.view = stack
            item.label = "Status"
            return item
        case "start": startItem = button("Start Bot", "play.fill", #selector(startBot)); return startItem
        case "stop": stopItem = button("Stop Bot", "stop.fill", #selector(stopBot)); return stopItem
        case "reload": return button("Reload", "arrow.clockwise", #selector(reload))
        case "logs": return button("Logs", "doc.text.magnifyingglass", #selector(openLogs))
        case "folder": return button("Project", "folder", #selector(openFolder))
        default: return nil
        }
    }

    // MARK: menus
    func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem(); main.addItem(appItem)
        let app = NSMenu()
        app.addItem(withTitle: "About Cautious Giggle", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Run Set Up…", action: #selector(openSetup), keyEquivalent: "")
        app.addItem(withTitle: "Change Project Folder…", action: #selector(changeFolder), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Cautious Giggle", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "Quit Cautious Giggle", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = app

        let editItem = NSMenuItem(); main.addItem(editItem)
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = edit

        let botItem = NSMenuItem(); main.addItem(botItem)
        let bot = NSMenu(title: "Bot")
        bot.addItem(withTitle: "Start Bot…", action: #selector(startBot), keyEquivalent: "")
        bot.addItem(withTitle: "Stop Bot…", action: #selector(stopBot), keyEquivalent: "")
        bot.addItem(.separator())
        bot.addItem(withTitle: "Reload Dashboard", action: #selector(reload), keyEquivalent: "r")
        bot.addItem(withTitle: "Open Logs", action: #selector(openLogs), keyEquivalent: "l")
        bot.addItem(withTitle: "Open Project Folder", action: #selector(openFolder), keyEquivalent: "")
        botItem.submenu = bot

        let winItem = NSMenuItem(); main.addItem(winItem)
        let win = NSMenu(title: "Window")
        win.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        win.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        winItem.submenu = win
        NSApp.windowsMenu = win
        NSApp.mainMenu = main
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
