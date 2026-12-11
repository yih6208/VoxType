import AVFoundation
import CoreAudio
import Foundation
import VoxASR

struct AudioInputDevice: Identifiable, Hashable {
    let id: AudioDeviceID
    let uid: String
    let name: String
}

enum AudioDevices {
    static func inputs() -> [AudioInputDevice] {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr
        else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids) == noErr
        else { return [] }
        return ids.compactMap { id in
            guard inputChannels(id) > 0, let uid = string(id, kAudioDevicePropertyDeviceUID),
                  let name = string(id, kAudioObjectPropertyName) else { return nil }
            return AudioInputDevice(id: id, uid: uid, name: name)
        }
    }

    static func deviceID(forUID uid: String) -> AudioDeviceID? { inputs().first { $0.uid == uid }?.id }

    static func defaultInputName() -> String? {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var id = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &id) == noErr
        else { return nil }
        return string(id, kAudioObjectPropertyName)
    }

    private static func inputChannels(_ id: AudioDeviceID) -> Int {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration,
                                              mScope: kAudioDevicePropertyScopeInput,
                                              mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &addr, 0, nil, &size) == noErr, size > 0 else { return 0 }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, raw) == noErr else { return 0 }
        let list = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        return list.reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    private static func string(_ id: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> String? {
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &value) == noErr,
              let v = value?.takeRetainedValue() else { return nil }
        return v as String
    }
}

enum RecorderError: LocalizedError {
    case noInput, deviceSelect(OSStatus), converter
    var errorDescription: String? {
        switch self {
        case .noInput: return "No microphone input found"
        case .deviceSelect(let s): return "Cannot switch to the selected microphone (\(s))"
        case .converter: return "Cannot create audio converter"
        }
    }
}

/// Captures the microphone and keeps a 16 kHz mono Float32 buffer.
///
/// After a dictation the microphone can stay open for a while (`stop(holdFor:)`): it then only fills a short
/// ring buffer, so the next dictation starts instantly and includes the audio from just before the key press
/// (`preRoll`), which is where the first syllable often is.
final class AudioRecorder {
    static let sampleRate = 16000.0

    private var engine: AVAudioEngine?
    private var engineUID: String?            // device the running engine was started for (nil = system default)
    private let lock = NSLock()
    private var samples: [Float] = []
    private var ring: [Float] = []            // last `ringSeconds` while idle and held open
    private var capturing = false
    private var holdTimer: DispatchWorkItem?
    private var configObserver: NSObjectProtocol?
    private let ringSeconds = 1.0
    /// Called on the audio thread with a 0…1 level.
    var onLevel: ((Float) -> Void)?
    /// Called once on the audio thread when a freshly started microphone delivers its first audio.
    var onFirstAudio: (() -> Void)?
    private var waitingForFirst = false

    var isRunning: Bool { engine?.isRunning ?? false }
    /// The microphone is open (held) and not recording.
    var isHeld: Bool { lock.lock(); defer { lock.unlock() }; return engine != nil && !capturing }

    /// Starts recording. Returns true when the microphone was already open: the recording then begins with
    /// up to `preRoll` seconds captured before this call, and `onFirstAudio` is not called.
    @discardableResult
    func start(deviceUID: String?, preRoll: Double) throws -> Bool {
        holdTimer?.cancel(); holdTimer = nil
        if let engine, engine.isRunning, engineUID == deviceUID {
            lock.lock()
            let n = min(ring.count, Int(preRoll * Self.sampleRate))
            samples = Array(ring.suffix(n))
            ring.removeAll(keepingCapacity: true)
            capturing = true
            lock.unlock()
            return true
        }
        stopEngine()
        lock.lock(); samples.removeAll(keepingCapacity: true); ring.removeAll(); capturing = true
        waitingForFirst = true; lock.unlock()

        let engine = AVAudioEngine()
        let input = engine.inputNode
        if let uid = deviceUID, let devID = AudioDevices.deviceID(forUID: uid), let unit = input.audioUnit {
            var dev = devID
            let st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                          &dev, UInt32(MemoryLayout<AudioDeviceID>.size))
            if st != noErr { throw RecorderError.deviceSelect(st) }
        }
        let inFormat = input.outputFormat(forBus: 0)
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else { throw RecorderError.noInput }
        guard let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Self.sampleRate,
                                            channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: inFormat, to: outFormat) else { throw RecorderError.converter }

        input.installTap(onBus: 0, bufferSize: 1024, format: inFormat) { [weak self] buffer, _ in
            guard let self else { return }
            let ratio = Self.sampleRate / inFormat.sampleRate
            let cap = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
            guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: cap) else { return }
            var fed = false
            var err: NSError?
            converter.convert(to: out, error: &err) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true
                status.pointee = .haveData
                return buffer
            }
            guard err == nil, let ch = out.floatChannelData?[0] else { return }
            let n = Int(out.frameLength)
            let chunk = UnsafeBufferPointer(start: ch, count: n)
            self.lock.lock()
            let rec = self.capturing
            if rec {
                self.samples.append(contentsOf: chunk)
            } else {
                self.ring.append(contentsOf: chunk)
                let maxN = Int(self.ringSeconds * Self.sampleRate)
                if self.ring.count > maxN { self.ring.removeFirst(self.ring.count - maxN) }
            }
            let first = self.waitingForFirst && n > 0
            if first { self.waitingForFirst = false }
            self.lock.unlock()
            if first { self.onFirstAudio?() }
            guard rec else { return }

            var sum: Float = 0
            for x in chunk { sum += x * x }
            let rms = sqrt(sum / Float(max(n, 1)))
            let db = 20 * log10(max(rms, 1e-6))          // ~ -60 (silence) … 0
            self.onLevel?(max(0, min(1, (db + 55) / 45)))
        }
        engine.prepare()
        try engine.start()
        self.engine = engine
        engineUID = deviceUID
        // Device change (unplugged headset, new default input): drop the held engine, the next start reopens.
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
            guard let self, self.isHeld else { return }
            AppLog.write("mic: configuration changed, closing held microphone")
            self.stopEngine()
        }
        return false
    }

    /// Stops recording and returns it. With `holdFor` > 0 the microphone stays open that long (ring buffer only).
    func stop(holdFor hold: Double = 0) -> [Float] {
        lock.lock()
        capturing = false
        let out = samples
        samples.removeAll(keepingCapacity: true)
        lock.unlock()
        if hold > 0, engine != nil {
            let item = DispatchWorkItem { [weak self] in self?.release() }
            holdTimer = item
            DispatchQueue.main.asyncAfter(deadline: .now() + hold, execute: item)
        } else {
            stopEngine()
        }
        return out
    }

    /// Closes a held microphone (no-op while recording).
    func release() {
        holdTimer?.cancel(); holdTimer = nil
        guard isHeld else { return }
        stopEngine()
        AppLog.write("mic: released")
    }

    /// Copy of the most recent `seconds` of audio (for live preview).
    func snapshot(lastSeconds seconds: Double) -> [Float] {
        lock.lock(); defer { lock.unlock() }
        let n = Int(seconds * Self.sampleRate)
        return samples.count > n ? Array(samples.suffix(n)) : samples
    }

    var duration: Double {
        lock.lock(); defer { lock.unlock() }
        return Double(samples.count) / Self.sampleRate
    }

    private func stopEngine() {
        if let configObserver { NotificationCenter.default.removeObserver(configObserver) }
        configObserver = nil
        guard let engine else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        self.engine = nil
        engineUID = nil
        lock.lock(); ring.removeAll(); capturing = false; lock.unlock()
    }
}

extension AudioDevices {
    /// Bluetooth headsets (AirPods …) switch to the low-quality hands-free profile when their microphone is used.
    static func isBluetooth(uid: String?) -> Bool {
        var id = AudioDeviceID(0)
        if let uid, let dev = deviceID(forUID: uid) {
            id = dev
        } else {
            var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                                  mScope: kAudioObjectPropertyScopeGlobal,
                                                  mElement: kAudioObjectPropertyElementMain)
            var size = UInt32(MemoryLayout<AudioDeviceID>.size)
            guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &id) == noErr
            else { return false }
        }
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyTransportType,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var t: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &t) == noErr else { return false }
        return t == kAudioDeviceTransportTypeBluetooth || t == kAudioDeviceTransportTypeBluetoothLE
    }

    static func inputName(uid: String?) -> String? {
        if let uid, let d = inputs().first(where: { $0.uid == uid }) { return d.name }
        return defaultInputName()
    }
}

/// Debug helper: read an audio file as 16 kHz mono Float32.
enum AudioFile {
    static func load16k(_ path: String) -> [Float]? { AudioFileReader.load16k(path) }
}
