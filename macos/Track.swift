// Track: one channel of the recording, placed on the shared timeline by buffer timestamps.
import AVFoundation
import CoreMedia

let outputRate = 16000.0
let gapThreshold = 0.2     // a timestamp jump larger than this (seconds) is a real gap
let driftThreshold = 0.02  // average offset (seconds) at which a channel is moved back into sync

func hostNow() -> Double { CMClockGetTime(CMClockGetHostTimeClock()).seconds }

/// Converts one source to 16 kHz mono and places it on the shared timeline.
final class Track {
    private(set) var lastArrival: Double?
    private var pending: [Float] = []   // samples not written yet; pending[0] is timeline sample `written`
    private var written = 0
    private var next = 0                // timeline sample that follows the last converted one
    private var converter: AVAudioConverter?
    private var offset = 0.0            // running average of (timestamp - position), in samples
    private let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: outputRate, channels: 1, interleaved: false)!

    /// `origin` is the host time of timeline sample 0. Before it is known, audio is only noted as arriving.
    func add(_ sample: CMSampleBuffer, origin: Double?, now: Double = hostNow()) {
        guard sample.isValid, sample.numSamples > 0, let mono = Track.mono(sample) else { return }
        lastArrival = now
        guard let origin else { return }
        var time = sample.presentationTimeStamp.seconds
        if !time.isFinite || abs(time - now) > 5 { time = now - Double(mono.frameLength) / mono.format.sampleRate }

        let position = (time - origin) * outputRate
        let jump = position - Double(next)
        if converter == nil || converter!.inputFormat != mono.format || abs(jump) > gapThreshold * outputRate {
            converter = AVAudioConverter(from: mono.format, to: outFormat)
            offset = 0
            next = Int(position.rounded())
            append(convert(mono))
            return
        }
        offset += (jump - offset) * 0.02
        if abs(offset) > driftThreshold * outputRate {
            next += Int(offset.rounded())
            offset = 0
        }
        append(convert(mono))
    }

    /// Adds samples at `next`: silence before them if that is later than the end, and without
    /// the part whose place is already taken if it is earlier.
    private func append(_ samples: [Float]) {
        let end = written + pending.count
        pending.append(contentsOf: repeatElement(0, count: max(0, next - end)))
        pending.append(contentsOf: samples.dropFirst(max(0, end - next)))
        next += samples.count
    }

    /// The next `count` samples of the timeline, with silence where nothing arrived.
    func take(_ count: Int) -> [Float] {
        var out = Array(pending.prefix(count))
        pending.removeFirst(out.count)
        out.append(contentsOf: repeatElement(0, count: count - out.count))
        written += count
        return out
    }

    private func convert(_ input: AVAudioPCMBuffer) -> [Float] {
        guard let converter else { return [] }
        let capacity = AVAudioFrameCount(Double(input.frameLength) * outputRate / input.format.sampleRate) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return [] }
        var given = false
        converter.convert(to: out, error: nil) { _, status in
            status.pointee = given ? .noDataNow : .haveData
            defer { given = true }
            return given ? nil : input
        }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }

    /// All channels of a sample buffer averaged into one, at the source's own rate.
    private static func mono(_ sample: CMSampleBuffer) -> AVAudioPCMBuffer? {
        guard let description = sample.formatDescription else { return nil }
        let format = AVAudioFormat(cmAudioFormatDescription: description)
        let frames = AVAudioFrameCount(sample.numSamples), channels = Int(format.channelCount)
        guard channels > 0, format.sampleRate > 0,
              let monoFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: format.sampleRate, channels: 1, interleaved: false),
              let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames),
              let out = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: frames) else { return nil }
        source.frameLength = frames
        out.frameLength = frames
        guard CMSampleBufferCopyPCMDataIntoAudioBufferList(sample, at: 0, frameCount: Int32(frames),
                                                           into: source.mutableAudioBufferList) == noErr else { return nil }
        let dst = out.floatChannelData![0], stride = source.stride, n = Int(frames)
        func mix(_ value: (Int, Int) -> Float) {
            for i in 0..<n {
                var sum: Float = 0
                for c in 0..<channels { sum += value(c, i * stride) }
                dst[i] = sum / Float(channels)
            }
        }
        if let d = source.floatChannelData { mix { d[$0][$1] } }
        else if let d = source.int16ChannelData { mix { Float(d[$0][$1]) / 32768 } }
        else if let d = source.int32ChannelData { mix { Float(d[$0][$1]) / 2147483648 } }
        else { return nil }
        return out
    }
}
