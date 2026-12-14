import CoreML
import Foundation

private final class CoreMLModelBox {
    let model: MLModel
    let inputName: String
    /// Maps logical output name (e.g. "regressors", "Identity", "heatmaps") -> CoreML output key
    let outputMap: [String: String]

    init(model: MLModel) {
        self.model = model
        self.inputName = model.modelDescription.inputDescriptionsByName.keys.first ?? "image"
        var map: [String: String] = [:]
        for key in model.modelDescription.outputDescriptionsByName.keys {
            map[key] = key
        }
        if let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String] {
            for (coremlKey, logicalName) in meta {
                if model.modelDescription.outputDescriptionsByName[coremlKey] != nil {
                    map[logicalName] = coremlKey
                }
            }
        }
        self.outputMap = map
    }
}

private func writeError(_ outErr: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?, _ message: String) {
    guard let outErr else { return }
    outErr.pointee = strdup(message)
}

@_cdecl("vtubeleaf_coreml_free_string")
public func vtubeleaf_coreml_free_string(_ ptr: UnsafeMutablePointer<CChar>?) {
    if let ptr {
        free(ptr)
    }
}

@_cdecl("vtubeleaf_coreml_load")
public func vtubeleaf_coreml_load(
    _ packagePathC: UnsafePointer<CChar>,
    _ cacheDirC: UnsafePointer<CChar>,
    _ computeUnit: Int32,
    _ outErr: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    let packagePath = String(cString: packagePathC)
    let cacheDir = String(cString: cacheDirC)
    let packageURL = URL(fileURLWithPath: packagePath)
    let modelName = packageURL.deletingPathExtension().lastPathComponent
    let cacheDirURL = URL(fileURLWithPath: cacheDir, isDirectory: true)
    let compiledURL = cacheDirURL.appendingPathComponent("\(modelName).mlmodelc", isDirectory: true)

    do {
        let fm = FileManager.default
        try fm.createDirectory(at: cacheDirURL, withIntermediateDirectories: true)

        var needsCompile = !fm.fileExists(atPath: compiledURL.path)
        if !needsCompile {
            let srcMod = (try? fm.attributesOfItem(atPath: packageURL.path)[.modificationDate] as? Date) ?? .distantPast
            let dstMod = (try? fm.attributesOfItem(atPath: compiledURL.path)[.modificationDate] as? Date) ?? .distantPast
            if srcMod > dstMod {
                needsCompile = true
            }
        }

        if needsCompile {
            let tempCompiled = try MLModel.compileModel(at: packageURL)
            if fm.fileExists(atPath: compiledURL.path) {
                try fm.removeItem(at: compiledURL)
            }
            try fm.moveItem(at: tempCompiled, to: compiledURL)
        }

        let config = MLModelConfiguration()
        switch computeUnit {
        case 0:
            config.computeUnits = .cpuOnly
        case 1:
            config.computeUnits = .cpuAndGPU
        default:
            config.computeUnits = .cpuAndNeuralEngine
        }
        let model = try MLModel(contentsOf: compiledURL, configuration: config)
        let box = CoreMLModelBox(model: model)
        return Unmanaged.passRetained(box).toOpaque()
    } catch {
        writeError(outErr, "CoreML load failed for \(modelName): \(error.localizedDescription)")
        return nil
    }
}

@_cdecl("vtubeleaf_coreml_unload")
public func vtubeleaf_coreml_unload(_ handle: UnsafeMutableRawPointer?) {
    guard let handle else { return }
    _ = Unmanaged<CoreMLModelBox>.fromOpaque(handle).takeRetainedValue()
}

private func copyStrided(_ arr: MLMultiArray, to dst: UnsafeMutablePointer<Float>, count: Int) {
    let dims = arr.shape.map { $0.intValue }
    let strides = arr.strides.map { $0.intValue }
    let rank = dims.count
    var isContiguous = true
    var expectedStride = 1
    for d in stride(from: rank - 1, through: 0, by: -1) {
        if dims[d] > 1 && strides[d] != expectedStride {
            isContiguous = false
            break
        }
        expectedStride *= dims[d]
    }
    if arr.dataType == .float32 {
        let src = arr.dataPointer.assumingMemoryBound(to: Float.self)
        if isContiguous {
            dst.update(from: src, count: count)
            return
        }
        var coords = [Int](repeating: 0, count: rank)
        var srcOffset = 0
        for outIdx in 0..<count {
            dst[outIdx] = src[srcOffset]
            var d = rank - 1
            while d >= 0 {
                coords[d] += 1
                srcOffset += strides[d]
                if coords[d] < dims[d] {
                    break
                }
                srcOffset -= coords[d] * strides[d]
                coords[d] = 0
                d -= 1
            }
        }
    } else if arr.dataType == .float16 {
        let src = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        if isContiguous {
            for i in 0..<count {
                dst[i] = Float(src[i])
            }
            return
        }
        var coords = [Int](repeating: 0, count: rank)
        var srcOffset = 0
        for outIdx in 0..<count {
            dst[outIdx] = Float(src[srcOffset])
            var d = rank - 1
            while d >= 0 {
                coords[d] += 1
                srcOffset += strides[d]
                if coords[d] < dims[d] {
                    break
                }
                srcOffset -= coords[d] * strides[d]
                coords[d] = 0
                d -= 1
            }
        }
    } else {
        var coords = [Int](repeating: 0, count: rank)
        for outIdx in 0..<count {
            dst[outIdx] = arr[coords.map { NSNumber(value: $0) }].floatValue
            var d = rank - 1
            while d >= 0 {
                coords[d] += 1
                if coords[d] < dims[d] {
                    break
                }
                coords[d] = 0
                d -= 1
            }
        }
    }
}

/// Runs a single-input CoreML model and copies requested float32 outputs into caller buffers.
/// `outputNames` and `outputBuffers` and `outputCaps` each have `outputCount` entries.
/// Writes actual element counts into `outputLens`. Returns 0 on success, non-zero on error.
@_cdecl("vtubeleaf_coreml_predict")
public func vtubeleaf_coreml_predict(
    _ handle: UnsafeMutableRawPointer?,
    _ inputData: UnsafePointer<Float>,
    _ inputShape: UnsafePointer<Int32>,
    _ inputRank: Int32,
    _ outputNames: UnsafePointer<UnsafePointer<CChar>?>,
    _ outputBuffers: UnsafePointer<UnsafeMutablePointer<Float>?>,
    _ outputCaps: UnsafePointer<Int32>,
    _ outputLens: UnsafeMutablePointer<Int32>,
    _ outputCount: Int32,
    _ outErr: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    guard let handle else {
        writeError(outErr, "Null CoreML model handle")
        return -1
    }
    let box = Unmanaged<CoreMLModelBox>.fromOpaque(handle).takeUnretainedValue()

    var shape: [NSNumber] = []
    var dims: [Int] = []
    for i in 0..<Int(inputRank) {
        let dim = Int(inputShape[i])
        dims.append(dim)
        shape.append(NSNumber(value: dim))
    }
    var strides = [Int](repeating: 1, count: dims.count)
    if dims.count > 1 {
        for i in stride(from: dims.count - 2, through: 0, by: -1) {
            strides[i] = strides[i + 1] * dims[i + 1]
        }
    }
    let nsStrides = strides.map { NSNumber(value: $0) }

    do {
        let mlArray = try MLMultiArray(
            dataPointer: UnsafeMutableRawPointer(mutating: inputData),
            shape: shape,
            dataType: .float32,
            strides: nsStrides,
            deallocator: nil
        )

        let provider = try MLDictionaryFeatureProvider(dictionary: [box.inputName: MLFeatureValue(multiArray: mlArray)])
        let result = try box.model.prediction(from: provider)

        for i in 0..<Int(outputCount) {
            guard let nameC = outputNames[i], let outBuf = outputBuffers[i] else {
                writeError(outErr, "Null output slot \(i)")
                return -2
            }
            let logicalName = String(cString: nameC)
            let coremlKey = box.outputMap[logicalName] ?? logicalName
            guard let fv = result.featureValue(for: coremlKey), let arr = fv.multiArrayValue else {
                writeError(outErr, "Missing CoreML output '\(logicalName)' (mapped '\(coremlKey)')")
                return -3
            }
            let count = arr.count
            let cap = Int(outputCaps[i])
            if count > cap {
                writeError(outErr, "Output '\(logicalName)' len \(count) exceeds cap \(cap)")
                return -4
            }
            copyStrided(arr, to: outBuf, count: count)
            outputLens[i] = Int32(count)
        }
        return 0
    } catch {
        writeError(outErr, "CoreML predict error: \(error.localizedDescription)")
        return -5
    }
}
