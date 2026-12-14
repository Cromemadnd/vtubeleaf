import AVFoundation
import CoreMedia
import CoreVideo
import Foundation

public typealias FrameCallback = @convention(c) (
    UnsafeMutableRawPointer?,
    UnsafePointer<UInt8>,
    UInt32,
    UInt32
) -> Void

private final class CaptureSessionBox: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    let queue = DispatchQueue(label: "com.moonrailgun.vtubeleaf.capture", qos: .userInteractive)
    let callback: FrameCallback
    let context: UnsafeMutableRawPointer?
    var rgbBuffer: [UInt8] = []

    init(callback: @escaping FrameCallback, context: UnsafeMutableRawPointer?) {
        self.callback = callback
        self.context = context
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let rgbSize = width * height * 3
        if rgbBuffer.count != rgbSize {
            rgbBuffer = [UInt8](repeating: 0, count: rgbSize)
        }
        let src = base.assumingMemoryBound(to: UInt8.self)
        rgbBuffer.withUnsafeMutableBufferPointer { dst in
            guard let dstBase = dst.baseAddress else { return }
            var outIdx = 0
            for y in 0..<height {
                let row = src.advanced(by: y * bytesPerRow)
                for x in 0..<width {
                    let p = x * 4
                    // kCVPixelFormatType_32BGRA -> RGB
                    dstBase[outIdx] = row[p + 2]
                    dstBase[outIdx + 1] = row[p + 1]
                    dstBase[outIdx + 2] = row[p]
                    outIdx += 3
                }
            }
            callback(context, dstBase, UInt32(width), UInt32(height))
        }
    }
}

@_cdecl("vtubeleaf_capture_start")
public func vtubeleaf_capture_start(
    _ cameraIndex: UInt32,
    _ callback: FrameCallback,
    _ context: UnsafeMutableRawPointer?
) -> UnsafeMutableRawPointer? {
    let auth = AVCaptureDevice.authorizationStatus(for: .video)
    if auth == .notDetermined {
        let sem = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .video) { _ in sem.signal() }
        _ = sem.wait(timeout: .now() + 15)
    }
    guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
        return nil
    }

    var deviceTypes: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera]
    if #available(macOS 14.0, *) {
        deviceTypes.append(.external)
    }
    let discovery = AVCaptureDevice.DiscoverySession(
        deviceTypes: deviceTypes,
        mediaType: .video,
        position: .unspecified
    )
    let physical = discovery.devices.filter { !$0.localizedName.contains("VTubeLeaf") }
    let chosen: AVCaptureDevice?
    if Int(cameraIndex) < physical.count {
        chosen = physical[Int(cameraIndex)]
    } else {
        chosen = physical.first ?? AVCaptureDevice.default(for: .video)
    }
    guard let device = chosen, let input = try? AVCaptureDeviceInput(device: device) else {
        return nil
    }

    let box = CaptureSessionBox(callback: callback, context: context)
    box.session.beginConfiguration()
    if box.session.canSetSessionPreset(.hd1280x720) {
        box.session.sessionPreset = .hd1280x720
    }
    guard box.session.canAddInput(input) else {
        box.session.commitConfiguration()
        return nil
    }
    box.session.addInput(input)

    let output = AVCaptureVideoDataOutput()
    output.alwaysDiscardsLateVideoFrames = true
    output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
    ]
    output.setSampleBufferDelegate(box, queue: box.queue)
    guard box.session.canAddOutput(output) else {
        box.session.commitConfiguration()
        return nil
    }
    box.session.addOutput(output)
    box.session.commitConfiguration()
    box.session.startRunning()
    return Unmanaged.passRetained(box).toOpaque()
}

@_cdecl("vtubeleaf_capture_stop")
public func vtubeleaf_capture_stop(_ handle: UnsafeMutableRawPointer?) {
    guard let handle else { return }
    let box = Unmanaged<CaptureSessionBox>.fromOpaque(handle).takeRetainedValue()
    box.session.stopRunning()
}
