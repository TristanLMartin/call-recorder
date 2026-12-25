// call-capture: the macOS audio source for record-call (built by install.sh).
//
// Captures the microphone and everything the Mac plays with ScreenCaptureKit, and writes one
// interleaved stereo stream to stdout: s16le, 16 kHz, left = mic, right = system audio.
// Both channels are placed on one timeline by their buffer timestamps; where a source
// delivers nothing (a device change, a stream restart), its channel is filled with silence.
//
//   call-capture [--mic NAME|ID] [--ready-file PATH] [--watch-pid PID]
//   call-capture --resolve-mic [NAME|ID]    print the name of the microphone that would be used
//   call-capture --list-mics                print the available microphones
//
// SIGINT or SIGTERM, or the exit of PID, ends the stream cleanly. Messages go to stderr.
// Exit status: 0 stopped, 1 error, 3 permission missing.
import AVFoundation
import CoreAudio
import CoreGraphics
import CoreMedia
import Darwin
import Foundation
import ScreenCaptureKit

let writeDelay = 0.6       // seconds a buffer may arrive late before silence is written in its place

func log(_ s: String) { FileHandle.standardError.write(Data("call-capture: \(s)\n".utf8)) }
func fail(_ s: String, status: Int32 = 1) -> Never { log(s); exit(status) }

// MARK: - Microphones

struct Mic: Equatable { let id: String, name: String }

func address(_ selector: AudioObjectPropertySelector,
             _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
}

func deviceString(_ device: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
    var a = address(selector), size = UInt32(MemoryLayout<CFString?>.size), value: Unmanaged<CFString>?
    guard AudioObjectGetPropertyData(device, &a, 0, nil, &size, &value) == noErr else { return nil }
    return value?.takeRetainedValue() as String?
}

func mic(_ device: AudioObjectID) -> Mic? {
    guard device != kAudioObjectUnknown, let id = deviceString(device, kAudioDevicePropertyDeviceUID) else { return nil }
    return Mic(id: id, name: deviceString(device, kAudioObjectPropertyName) ?? id)
}

func allMics() -> [Mic] {
    let system = AudioObjectID(kAudioObjectSystemObject)
    var a = address(kAudioHardwarePropertyDevices), size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(system, &a, 0, nil, &size) == noErr else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(system, &a, 0, nil, &size, &ids) == noErr else { return [] }
    return ids.filter { id in
        var streams = address(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput), n: UInt32 = 0
        return AudioObjectGetPropertyDataSize(id, &streams, 0, nil, &n) == noErr && n > 0
    }.compactMap(mic)
}

func defaultMic() -> Mic? {
    var a = address(kAudioHardwarePropertyDefaultInputDevice), id = AudioObjectID(0)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &a, 0, nil, &size, &id) == noErr else { return nil }
    return mic(id)
}

func findMic(_ wanted: String) -> Mic? { allMics().first { $0.id == wanted || $0.name == wanted } }

// MARK: - Permissions

/// The app macOS most likely shows in Privacy & Security: the outermost .app this was started from.
func startingApp() -> String {
    var pid = getppid(), found = "the app you started this from (for example Terminal)"
    while pid > 1 {
        var path = [CChar](repeating: 0, count: 4096)
        if proc_pidpath(pid, &path, UInt32(path.count)) > 0 {
            let p = String(cString: path)
            if let r = p.range(of: ".app/Contents/MacOS/") {
                let app = String(p[..<r.lowerBound])
                let outer = app.components(separatedBy: ".app/").first ?? app
                found = "\"\((outer as NSString).lastPathComponent)\""
            }
        }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else { break }
        pid = pid_t(info.pbi_ppid)
    }
    return found
}

/// Asks for missing permissions, and exits with a clear message if one is not granted.
func requirePermissions() {
    var missing: [String] = []
    if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
        let answered = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .audio) { _ in answered.signal() }
        answered.wait()
    }
    if AVCaptureDevice.authorizationStatus(for: .audio) != .authorized { missing.append("Microphone") }
    if !CGPreflightScreenCaptureAccess() && !CGRequestScreenCaptureAccess() {
        missing.append("Screen & System Audio Recording")
    }
    guard !missing.isEmpty else { return }
    fail("""
        macOS has not given permission for: \(missing.joined(separator: ", ")).
        Open System Settings > Privacy & Security, turn on \(startingApp()) under each of these,
        then quit and reopen that app and try again. Nothing was recorded.
        """, status: 3)
}

// MARK: - Capture

final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    private let queue = DispatchQueue(label: "capture")       // owns all state below
    private let writer = DispatchQueue(label: "writer")       // stdout; may block without delaying capture
    private let wantedMic: String?, readyFile: String?
    private let micTrack = Track(), systemTrack = Track()
    private var stream: SCStream?
    private var currentMic: Mic?
    private var origin: Double?
    private var framesWritten = 0
    private var micSince = 0.0, streamSince = 0.0             // when the mic / the stream was last (re)started
    private var restarts = 0
    private var changing = false, ending = false, finishing = false
    private var pendingDeviceCheck: DispatchWorkItem?
    private var sources: [Any] = []                           // keeps timers and signal sources alive

    init(mic: String?, readyFile: String?) {
        wantedMic = mic
        self.readyFile = readyFile
    }

    func run(watching pid: pid_t?) {
        signal(SIGPIPE, SIG_IGN)
        for s in [SIGINT, SIGTERM, SIGHUP] {
            signal(s, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: s, queue: queue)
            source.setEventHandler { self.finish(0) }
            source.resume()
            sources.append(source)
        }
        if let pid {
            let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: queue)
            source.setEventHandler { self.finish(0) }
            source.resume()
            sources.append(source)
            if kill(pid, 0) != 0 && errno == ESRCH { exit(0) }
        }
        for selector in [kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDevices] {
            var a = address(selector)
            AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &a, queue) { _, _ in
                self.devicesChanged()
            }
        }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: 0.1)
        timer.setEventHandler { self.tick() }
        timer.resume()
        sources.append(timer)
        queue.async { self.startStream() }
    }

    // ---- the stream

    private func pickMic() -> Mic? { wantedMic.flatMap(findMic) ?? defaultMic() }

    private func configuration() -> SCStreamConfiguration {
        let c = SCStreamConfiguration()
        c.capturesAudio = true
        c.sampleRate = 48000
        c.channelCount = 2
        c.captureMicrophone = currentMic != nil
        c.microphoneCaptureDeviceID = currentMic?.id
        // No screen output is attached; these keep the unused video side as small as possible.
        c.width = 2
        c.height = 2
        c.minimumFrameInterval = CMTime(value: 1, timescale: 1)
        c.showsCursor = false
        return c
    }

    private func startStream() {
        guard !finishing else { return }
        changing = true
        currentMic = pickMic()
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: false) { content, error in
            self.queue.async {
                guard !self.finishing else { return }
                guard let display = content?.displays.first else {
                    return self.streamFailed(error, "no display to attach the audio capture to")
                }
                let filter = SCContentFilter(display: display, excludingApplications: [], exceptingWindows: [])
                let stream = SCStream(filter: filter, configuration: self.configuration(), delegate: self)
                do {
                    try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: self.queue)
                    try stream.addStreamOutput(self, type: .microphone, sampleHandlerQueue: self.queue)
                } catch { return self.streamFailed(error, "cannot attach to the audio stream") }
                self.stream = stream
                stream.startCapture { error in
                    self.queue.async {
                        guard self.stream === stream else { return }
                        if let error { return self.streamFailed(error, "capture did not start") }
                        self.changing = false
                        self.streamSince = hostNow()
                        self.micSince = hostNow()
                        self.devicesChanged()   // the default may have changed while starting
                    }
                }
            }
        }
    }

    private func restart(_ why: String) {
        restarts += 1
        guard restarts <= 10 else { log("\(why); giving up"); return finish(1) }
        log("\(why); restarting the capture")
        changing = true
        let old = stream
        stream = nil
        old?.stopCapture { _ in }
        queue.asyncAfter(deadline: .now() + 0.5) { self.startStream() }
    }

    private func streamFailed(_ error: Error?, _ what: String) {
        guard !finishing else { return }
        let e = error as NSError?
        let text = e.map { "\(what): \($0.localizedDescription) (\($0.domain) \($0.code))" } ?? what
        let sck = e?.domain == SCStreamErrorDomain ? e?.code : nil
        if sck == SCStreamError.Code.userDeclined.rawValue {
            log("macOS refused the capture: Screen & System Audio Recording is not allowed for \(startingApp())")
            return finish(3)
        }
        if sck == SCStreamError.Code.userStopped.rawValue {
            log("the capture was stopped from the macOS menu bar")
            return finish(0)
        }
        if origin == nil && restarts >= 2 { log(text); return finish(1) }
        restart(text)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        queue.async {
            guard self.stream === stream else { return }
            self.streamFailed(error, "the capture stopped")
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        guard stream === self.stream, !finishing else { return }
        switch type {
        case .audio: systemTrack.add(sample, origin: origin)
        case .microphone: micTrack.add(sample, origin: origin)
        default: break
        }
    }

    // ---- microphone changes (AirPods connected or disconnected, another default input)

    private func devicesChanged() {
        pendingDeviceCheck?.cancel()
        let check = DispatchWorkItem { self.followMic() }
        pendingDeviceCheck = check
        queue.asyncAfter(deadline: .now() + 0.4, execute: check)   // let the audio system settle
    }

    private func followMic() {
        guard !finishing, !changing, let stream else { return }
        let mic = pickMic()
        guard mic != currentMic else { return }
        currentMic = mic
        log(mic.map { "microphone is now \($0.name)" } ?? "no microphone is connected; recording system audio only")
        changing = true
        stream.updateConfiguration(configuration()) { error in
            self.queue.async {
                guard self.stream === stream else { return }
                self.changing = false
                self.micSince = hostNow()
                if let error { return self.restart("cannot switch microphones (\(error.localizedDescription))") }
                self.devicesChanged()
            }
        }
    }

    // ---- output

    private func tick() {
        guard !finishing else { return }
        let now = hostNow()
        if origin == nil {
            if micTrack.lastArrival != nil && systemTrack.lastArrival != nil { ready(now) }
            else if !changing && now - streamSince > 8 {
                let silent = [micTrack.lastArrival == nil ? "the microphone" : nil,
                              systemTrack.lastArrival == nil ? "the system audio" : nil].compactMap { $0 }
                log("no audio is arriving from \(silent.joined(separator: " or "))")
                return finish(1)
            }
            return
        }
        emit(until: now - writeDelay)
        guard !changing else { return }
        if currentMic != nil && now - max(micTrack.lastArrival ?? 0, micSince) > 3 {
            restart("the microphone stopped delivering audio")
        } else if now - max(systemTrack.lastArrival ?? 0, streamSince) > 3 {
            restart("the system audio stopped delivering")
        } else if now - streamSince > 60 {
            restarts = 0
        }
    }

    private func ready(_ now: Double) {
        origin = now
        if let readyFile, !FileManager.default.createFile(atPath: readyFile, contents: Data("\(currentMic?.name ?? "")\n".utf8),
                                                          attributes: [.posixPermissions: 0o600]) {
            log("cannot write \(readyFile)")
            finish(1)
        }
    }

    private func emit(until time: Double) {
        guard let origin else { return }
        let count = Int((time - origin) * outputRate) - framesWritten
        guard count > 0 else { return }
        framesWritten += count
        let left = micTrack.take(count), right = systemTrack.take(count)
        var out = [Int16](repeating: 0, count: count * 2)
        for i in 0..<count {
            out[2 * i] = Int16(max(-1, min(1, left[i])) * 32767).littleEndian
            out[2 * i + 1] = Int16(max(-1, min(1, right[i])) * 32767).littleEndian
        }
        writer.async {
            out.withUnsafeBytes { bytes in
                var done = 0
                while done < bytes.count {
                    let n = write(STDOUT_FILENO, bytes.baseAddress! + done, bytes.count - done)
                    if n > 0 { done += n } else if errno != EINTR { exit(0) }   // the reader is gone
                }
            }
        }
    }

    private func finish(_ status: Int32) {
        guard !ending else { return }
        ending = true
        // Buffers still on their way get a moment to arrive, so the last words are kept.
        let end = hostNow()
        queue.asyncAfter(deadline: .now() + (origin == nil ? 0 : 0.3)) {
            self.finishing = true
            self.emit(until: end)
            self.stream?.stopCapture { _ in }
            self.writer.async { exit(status) }
        }
    }
}

// MARK: - Main

var micName: String?, readyFile: String?, watchPid: pid_t?
var args = Array(CommandLine.arguments.dropFirst())
func value(_ option: String) -> String {
    guard !args.isEmpty else { fail("\(option) needs a value") }
    return args.removeFirst()
}
func checkedMic(_ name: String?) -> Mic {
    if let name, !name.isEmpty {
        guard let m = findMic(name) else { fail("microphone '\(name)' not found (list them with: \(CommandLine.arguments[0]) --list-mics)") }
        return m
    }
    guard let m = defaultMic() else { fail("no microphone is connected") }
    return m
}

while !args.isEmpty {
    let option = args.removeFirst()
    switch option {
    case "--mic": micName = value(option)
    case "--ready-file": readyFile = value(option)
    case "--watch-pid":
        guard let pid = pid_t(value(option)), pid > 0 else { fail("--watch-pid needs a process id") }
        watchPid = pid
    case "--resolve-mic":
        print(checkedMic(args.first).name)
        exit(0)
    case "--list-mics":
        let standard = defaultMic()
        for m in allMics() { print("\(m.name)\t\(m.id)\(m == standard ? "\t(default)" : "")") }
        exit(0)
    default: fail("unknown option: \(option)")
    }
}
if micName?.isEmpty == true { micName = nil }
_ = checkedMic(micName)
requirePermissions()
_ = CGMainDisplayID()   // connects to the window server, which ScreenCaptureKit needs in a command-line program
let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleSystemSleepDisabled], reason: "Recording a call")
let capture = Capture(mic: micName, readyFile: readyFile)
capture.run(watching: watchPid)
dispatchMain()
