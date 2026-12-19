import AVFoundation
import ApplicationServices
import Cocoa
import Foundation

final class VoiceTriggerAppDelegate: NSObject, NSApplicationDelegate {
    // Trust signed Info.plist first to prevent TCC privilege inheritance via env overrides
    private lazy var projectDir: String = {
        if let plistDir = Bundle.main.object(forInfoDictionaryKey: "VoiceTriggerProjectDir") as? String, !plistDir.isEmpty {
            return plistDir
        }
        return FileManager.default.currentDirectoryPath
    }()

    private let logQueue = DispatchQueue(label: "com.local.macos-voiceprint-wake-trigger.log")
    private var statusItem: NSStatusItem!
    private var statusMenuItem: NSMenuItem!
    private var toggleMenuItem: NSMenuItem!
    private var childProcess: Process?
    private var logHandle: FileHandle?
    private var isPaused = false
    private var isQuitting = false
    private var restartAttempts = 0

    private var logPath: String {
        "\(projectDir)/logs/voice-trigger.log"
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        setupMenuBar()
        prepareLogFile()
        requestPermissionsAndStart()
    }

    func applicationWillTerminate(_ notification: Notification) {
        isQuitting = true
        stopListener()
        logQueue.sync {
            try? logHandle?.close()
            logHandle = nil
        }
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            btn.title = "MIC"
            btn.toolTip = "macOS Voiceprint Wake Trigger"
        }

        let menu = NSMenu()
        statusMenuItem = NSMenuItem(title: "Status: Starting...", action: nil, keyEquivalent: "")
        statusMenuItem.isEnabled = false
        menu.addItem(statusMenuItem)

        menu.addItem(NSMenuItem.separator())

        toggleMenuItem = NSMenuItem(title: "Pause Listener", action: #selector(togglePause), keyEquivalent: "p")
        toggleMenuItem.target = self
        menu.addItem(toggleMenuItem)

        let restartItem = NSMenuItem(title: "Restart Listener", action: #selector(restartClicked), keyEquivalent: "r")
        restartItem.target = self
        menu.addItem(restartItem)

        let logItem = NSMenuItem(title: "Open Log File", action: #selector(openLog), keyEquivalent: "l")
        logItem.target = self
        menu.addItem(logItem)

        menu.addItem(NSMenuItem.separator())

        let micPermItem = NSMenuItem(title: "Microphone Settings...", action: #selector(openMicSettings), keyEquivalent: "")
        micPermItem.target = self
        menu.addItem(micPermItem)

        let axPermItem = NSMenuItem(title: "Accessibility Settings...", action: #selector(openAccessibilitySettings), keyEquivalent: "")
        axPermItem.target = self
        menu.addItem(axPermItem)

        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "Quit VoiceTrigger", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    private func prepareLogFile() {
        logQueue.sync {
            let fm = FileManager.default
            let logsDir = "\(projectDir)/logs"
            try? fm.createDirectory(atPath: logsDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            if !fm.fileExists(atPath: logPath) {
                fm.createFile(atPath: logPath, contents: nil, attributes: [.posixPermissions: 0o600])
            } else {
                try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: logPath)
            }
            logHandle = FileHandle(forWritingAtPath: logPath)
            _ = try? logHandle?.seekToEnd()
        }
        appendLog("=== VoiceTrigger.app started (projectDir=\(projectDir)) ===")
    }

    private func writeRawLogData(_ data: Data) {
        logQueue.async { [weak self] in
            guard let handle = self?.logHandle else { return }
            try? handle.write(contentsOf: data)
        }
    }

    private func appendLog(_ message: String) {
        let formatter = ISO8601DateFormatter()
        let line = "[\(formatter.string(from: Date()))] \(message)\n"
        if let data = line.data(using: .utf8) {
            writeRawLogData(data)
        }
    }

    private func updateStatus(_ text: String, badge: String) {
        DispatchQueue.main.async {
            self.statusMenuItem.title = "Status: \(text)"
            self.statusItem.button?.title = badge
        }
    }

    private func isSafeOwnedExecutable(_ path: String) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path) else {
            return false
        }
        let ownerUid = (attrs[.ownerAccountID] as? NSNumber)?.uint32Value
        let perms = (attrs[.posixPermissions] as? NSNumber)?.uint16Value ?? 0o777
        let ownedByCurrentUser = (ownerUid == getuid())
        let notWorldWritable = (perms & 0o002) == 0
        return ownedByCurrentUser && notWorldWritable
    }

    private func requestPermissionsAndStart() {
        let axOpts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        let axTrusted = AXIsProcessTrustedWithOptions(axOpts)
        appendLog("Accessibility trusted: \(axTrusted)")

        let authStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        switch authStatus {
        case .authorized:
            appendLog("Microphone authorized.")
            startListener()
        case .notDetermined:
            updateStatus("Requesting Microphone...", badge: "MIC?")
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                self.appendLog("Microphone permission result: \(granted)")
                DispatchQueue.main.async {
                    if granted {
                        self.startListener()
                    } else {
                        self.updateStatus("Microphone Permission Denied", badge: "MIC!")
                    }
                }
            }
        default:
            appendLog("Microphone denied/restricted (\(authStatus.rawValue)).")
            updateStatus("Enable Microphone in System Settings", badge: "MIC!")
        }
    }

    private func startListener() {
        guard !isPaused, !isQuitting else { return }
        stopListener()

        let pythonPath = "\(projectDir)/.venv/bin/python"
        guard FileManager.default.fileExists(atPath: pythonPath) else {
            appendLog("ERROR: Python venv not found at \(pythonPath)")
            updateStatus("Error: .venv missing", badge: "ERR")
            return
        }
        guard isSafeOwnedExecutable(pythonPath) else {
            appendLog("SECURITY: Refusing untrusted or world-writable Python binary at \(pythonPath)")
            updateStatus("Security Error: check venv permissions", badge: "ERR")
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = ["-u", "-m", "src.listen"]
        proc.currentDirectoryURL = URL(fileURLWithPath: projectDir)

        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        proc.environment = env

        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe

        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            self?.writeRawLogData(data)
        }

        proc.terminationHandler = { [weak self] terminated in
            pipe.fileHandleForReading.readabilityHandler = nil
            guard let self = self else { return }
            self.appendLog("Listener exited with status \(terminated.terminationStatus)")
            DispatchQueue.main.async {
                if self.isQuitting || self.isPaused {
                    return
                }
                self.restartAttempts += 1
                if self.restartAttempts > 5 {
                    self.updateStatus("Stopped after 5 failures (click Restart)", badge: "ERR")
                    self.appendLog("Auto-restart halted after 5 consecutive failures.")
                    return
                }
                let backoff = min(30.0, 3.0 * pow(2.0, Double(self.restartAttempts - 1)))
                self.updateStatus("Restarting in \(Int(backoff))s...", badge: "SYNC")
                DispatchQueue.main.asyncAfter(deadline: .now() + backoff) {
                    if !self.isQuitting && !self.isPaused {
                        self.startListener()
                    }
                }
            }
        }

        do {
            try proc.run()
            childProcess = proc
            DispatchQueue.main.asyncAfter(deadline: .now() + 10.0) { [weak self] in
                if self?.childProcess?.isRunning == true {
                    self?.restartAttempts = 0
                }
            }
            let axTrusted = AXIsProcessTrusted()
            if axTrusted {
                updateStatus("Active (Voiceprint Lock ON)", badge: "MIC")
            } else {
                updateStatus("Active (Accessibility optional)", badge: "MIC*")
            }
            appendLog("src.listen started (PID \(proc.processIdentifier))")
        } catch {
            appendLog("ERROR starting listener: \(error)")
            updateStatus("Failed to start listener", badge: "ERR")
        }
    }

    private func stopListener() {
        if let proc = childProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
        childProcess = nil
    }

    @objc private func togglePause() {
        isPaused.toggle()
        if isPaused {
            stopListener()
            toggleMenuItem.title = "Resume Listener"
            updateStatus("Paused", badge: "IDLE")
            appendLog("Listener paused by user.")
        } else {
            restartAttempts = 0
            toggleMenuItem.title = "Pause Listener"
            appendLog("Listener resumed by user.")
            startListener()
        }
    }

    @objc private func restartClicked() {
        isPaused = false
        restartAttempts = 0
        toggleMenuItem.title = "Pause Listener"
        appendLog("Manual restart requested.")
        startListener()
    }

    @objc private func openLog() {
        NSWorkspace.shared.open(URL(fileURLWithPath: logPath))
    }

    @objc private func openMicSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func quitApp() {
        isQuitting = true
        stopListener()
        NSApp.terminate(nil)
    }
}

let app = NSApplication.shared
let delegate = VoiceTriggerAppDelegate()
app.delegate = delegate
app.run()
