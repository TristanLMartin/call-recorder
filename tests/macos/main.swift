// Checks Track (macos/Track.swift) with made-up audio buffers: no devices, no permissions.
// Built and run by tests/test_macos_track.py. Exits 1 if a check fails.
import AVFoundation
import CoreMedia

let origin = 1000.0
var failures = 0
func check(_ ok: Bool, _ what: String) {
    print("\(ok ? "ok" : "FAILED"): \(what)")
    if !ok { failures += 1 }
}

/// A buffer of `seconds` at `rate`, starting at `time`; every sample is `level`.
func buffer(at time: Double, seconds: Double = 0.02, rate: Double, channels: UInt32 = 1, level: Float = 0.5) -> CMSampleBuffer {
    let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels)!
    let frames = AVAudioFrameCount((seconds * rate).rounded())
    let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
    pcm.frameLength = frames
    for c in 0..<Int(channels) { for i in 0..<Int(frames) { pcm.floatChannelData![c][i] = level } }
    var sample: CMSampleBuffer?
    var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: CMTimeScale(rate)),
                                    presentationTimeStamp: CMTime(seconds: time, preferredTimescale: 1_000_000_000),
                                    decodeTimeStamp: .invalid)
    CMSampleBufferCreate(allocator: nil, dataBuffer: nil, dataReady: false, makeDataReadyCallback: nil, refcon: nil,
                         formatDescription: format.formatDescription, sampleCount: CMItemCount(frames),
                         sampleTimingEntryCount: 1, sampleTimingArray: &timing, sampleSizeEntryCount: 0,
                         sampleSizeArray: nil, sampleBufferOut: &sample)
    CMSampleBufferSetDataBufferFromAudioBufferList(sample!, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil,
                                                   flags: 0, bufferList: pcm.audioBufferList)
    return sample!
}

/// Feeds buffers covering `from..<to` (seconds after the origin).
func feed(_ track: Track, _ from: Double, _ to: Double, rate: Double, channels: UInt32 = 1, clock: Double = 1) {
    let count = Int(((to - from) / 0.02).rounded())
    for i in 0..<count {
        let t = origin + from + Double(i) * 0.02 * clock
        track.add(buffer(at: t, rate: rate, channels: channels), origin: origin, now: t + 0.05)
    }
}
/// The first and last sample louder than half of the fed level.
func loud(_ s: ArraySlice<Float>) -> (Int, Int) {
    (s.firstIndex { $0 > 0.25 } ?? -1, s.lastIndex { $0 > 0.25 } ?? -1)
}
func near(_ a: Int, _ b: Int, _ tolerance: Int = 40) -> Bool { abs(a - b) <= tolerance }

for (rate, channels) in [(48000.0, UInt32(2)), (44100, 1), (24000, 1), (16000, 1)] {
    let t = Track()
    feed(t, 0.5, 2.5, rate: rate, channels: channels)
    let out = t.take(48000), (a, b) = loud(out[...])
    check(near(a, 8000) && near(b, 40000), "\(Int(rate)) Hz, \(channels) channel(s): placed by timestamp (\(a)...\(b))")
    check(out[8100..<39900].allSatisfy { $0 > 0.4 && $0 < 0.6 }, "\(Int(rate)) Hz: no holes, level kept")
}
do {   // AirPods: the mic goes away for 1.5 s and comes back with another sample rate
    let t = Track()
    feed(t, 0, 1, rate: 48000, channels: 1)
    feed(t, 2.5, 3.5, rate: 24000)
    let out = t.take(64000)
    check(near(loud(out[..<30000]).1, 16000) && near(loud(out[30000...]).0, 40000), "a gap is silence and the rest stays in place")
}
do {   // silence already written in place of late audio is not written again
    let t = Track()
    feed(t, 0, 1, rate: 16000)
    _ = t.take(24000)
    feed(t, 1, 2, rate: 16000)
    check(near(loud(t.take(16000)[...]).1, 8000), "late audio does not shift what follows")
}
do {   // a device clock 0.1% off over 100 s: 100 ms without correction
    let t = Track()
    feed(t, 0, 100, rate: 48000, clock: 1.001)
    let end = loud(t.take(1_700_000)[...]).1
    check(near(end, Int(100.1 * 16000), 640), "clock drift is corrected (off by \(end - 1_601_600) samples)")
}
do {   // timestamps from an unrelated clock
    let t = Track()
    for i in 0..<50 { t.add(buffer(at: 5 + Double(i) * 0.02, rate: 48000), origin: origin, now: origin + 1.02 + Double(i) * 0.02) }
    check(near(loud(t.take(48000)[...]).0, 16000), "unusable timestamps fall back to the arrival time")
}
exit(failures == 0 ? 0 : 1)
