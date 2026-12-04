import Foundation
import CryptoKit
import os
@preconcurrency import Metal
@preconcurrency import MetalFX

/// The device, its Metal 4 queues, and every pipeline the engine runs. Built once; a pipeline that
/// cannot be built is a startup failure with the function's name on it, not an error that
/// surfaces later from whichever frame first needed it.
final class GPUContext: @unchecked Sendable {

    struct Pipelines {
        let sharpen: any MTLComputePipelineState
        let sharpenHDR: any MTLComputePipelineState
        let fxaa: any MTLComputePipelineState
        let fxaaHDR: any MTLComputePipelineState
        let smaaEdges: any MTLComputePipelineState
        let smaaEdgesHDR: any MTLComputePipelineState
        let smaaWeights: any MTLComputePipelineState
        let smaaBlend: any MTLComputePipelineState
        let luma: any MTLComputePipelineState
        let lumaHDR: any MTLComputePipelineState
        let copyMotion: any MTLComputePipelineState
        let despeckle: any MTLComputePipelineState
        let globalMotion: any MTLComputePipelineState
        let stabilityBlend: any MTLComputePipelineState
        let stabilityBlendHDR: any MTLComputePipelineState
        let stabilityBlendFromYUV: any MTLComputePipelineState
        let stabilityBlendFromYUVResampled: any MTLComputePipelineState
        let convertTo420: any MTLComputePipelineState
        let convertTo420Resampled: any MTLComputePipelineState
        let demagnifyNearest: any MTLComputePipelineState
        let demagnifyBilinear: any MTLComputePipelineState
        let demagnifyBilinearHDR: any MTLComputePipelineState
        let present: any MTLRenderPipelineState
        let presentHDR: any MTLRenderPipelineState
        /// The same, sampling the nearest texel, for content magnified as blocks (`ContentResolution`).
        let presentNearest: any MTLRenderPipelineState
        let presentNearestHDR: any MTLRenderPipelineState
        /// The HUD, blended over the picture.
        let sprite: any MTLRenderPipelineState
        let spriteHDR: any MTLRenderPipelineState
    }

    let device: any MTLDevice
    /// Builds the pipelines and the MetalFX effects, which Metal 4 makes for its own command buffers.
    let compiler: any MTL4Compiler
    let pipelines: Pipelines
    let reports: GPUReports
    var errors: ErrorLog { reports.errors }

    /// The capture path: conversions, sharpening and anti-aliasing, the motion field, the Neural Engine's input.
    let capture: GPULane
    /// MetalFX interpolation, which can take a large part of a capture interval and holds up nothing else.
    let interpolation: GPULane
    /// Presentation: the blend of a generated image with its captures, the upscale, the drawable.
    let render: GPULane

    var failureGeneration: Int { reports.failureGeneration }

    /// Seconds of GPU time the pipeline has used since it started.
    var busyTime: Double { reports.busyTime }

    private init(device: any MTLDevice, compiler: any MTL4Compiler, pipelines: Pipelines, reports: GPUReports,
                 capture: GPULane, interpolation: GPULane, render: GPULane) {
        self.device = device
        self.compiler = compiler
        self.pipelines = pipelines
        self.reports = reports
        self.capture = capture
        self.interpolation = interpolation
        self.render = render
    }

    static var shaderLibraryURL: URL? {
        let executable = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
        let directory = executable.deletingLastPathComponent()
        var candidates: [URL] = []
        if let configured = ProcessInfo.processInfo.environment["GOOSE_METALGOOSE_LIBRARY"] {
            candidates.append(URL(fileURLWithPath: configured))
        }
        if let resources = Bundle.main.resourceURL {
            candidates.append(resources.appendingPathComponent("MetalGoose/default.metallib"))
            candidates.append(resources.appendingPathComponent("default.metallib"))
        }
        candidates.append(directory.appendingPathComponent("../Resources/MetalGoose/default.metallib").standardizedFileURL)
        candidates.append(directory.appendingPathComponent("../Resources/default.metallib").standardizedFileURL)
        candidates.append(directory.appendingPathComponent("default.metallib"))
        return candidates.first { FileManager.default.isReadableFile(atPath: $0.path) }
    }

    static func make() -> Result<GPUContext, MGError> {
        guard let device = MTLCreateSystemDefaultDevice() else { return .failure(.metalDeviceUnavailable) }
        let reports = GPUReports()
        guard let capture = GPULane(device: device, label: "capture", reports: reports, signalsProgress: true),
              let interpolation = GPULane(device: device, label: "interpolation", reports: reports, signalsProgress: true),
              let render = GPULane(device: device, label: "render", reports: reports, signalsProgress: false) else {
            return .failure(.commandQueueUnavailable)
        }
        // A subprocess does not have Xcode's app-bundle default-library lookup. The build helper
        // and Goose HUB packaging place our shaders at one of these explicit locations.
        let libraryURL = Self.shaderLibraryURL
        let library: (any MTLLibrary)?
        if let libraryURL {
            library = try? device.makeLibrary(URL: libraryURL)
        } else {
            library = device.makeDefaultLibrary()
        }
        guard let library else { return .failure(.pipelineSetupFailed("MetalGoose shader library was not found or could not be loaded")) }

        do {
            let archiveURL = Self.pipelineArchiveURL(device: device, libraryURL: libraryURL)
            var cachedArchive: (any MTL4Archive)?
            if let archiveURL, FileManager.default.isReadableFile(atPath: archiveURL.path) {
                cachedArchive = try? device.makeArchive(url: archiveURL)
                if cachedArchive == nil { try? FileManager.default.removeItem(at: archiveURL) }
            }

            let runtimeCompiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
            let compileCompiler: any MTL4Compiler
            var serializer: (any MTL4PipelineDataSetSerializer)?
            var taskOptions: MTL4CompilerTaskOptions?

            if let cachedArchive {
                compileCompiler = runtimeCompiler
                let options = MTL4CompilerTaskOptions()
                options.lookupArchives = [cachedArchive]
                taskOptions = options
            } else {
                let serializerDescriptor = MTL4PipelineDataSetSerializerDescriptor()
                serializerDescriptor.configuration = [.captureBinaries]
                let dataSet = device.makePipelineDataSetSerializer(descriptor: serializerDescriptor)
                let startupDescriptor = MTL4CompilerDescriptor()
                startupDescriptor.pipelineDataSetSerializer = dataSet
                compileCompiler = try device.makeCompiler(descriptor: startupDescriptor)
                serializer = dataSet
            }

            func function(_ name: String) throws -> MTL4LibraryFunctionDescriptor {
                guard library.functionNames.contains(name) else {
                    throw MGError.pipelineSetupFailed("missing shader function \(name)")
                }
                let function = MTL4LibraryFunctionDescriptor()
                function.name = name
                function.library = library
                return function
            }
            func compute(_ name: String) throws -> any MTLComputePipelineState {
                let descriptor = MTL4ComputePipelineDescriptor()
                descriptor.computeFunctionDescriptor = try function(name)
                if let taskOptions {
                    return try compileCompiler.makeComputePipelineState(descriptor: descriptor, compilerTaskOptions: taskOptions)
                }
                return try compileCompiler.makeComputePipelineState(descriptor: descriptor)
            }
            func makePresentDescriptor(fragment: String, format: MTLPixelFormat) throws -> MTL4RenderPipelineDescriptor {
                let descriptor = MTL4RenderPipelineDescriptor()
                descriptor.vertexFunctionDescriptor = try function("present_vertex")
                descriptor.fragmentFunctionDescriptor = try function(fragment)
                descriptor.colorAttachments[0].pixelFormat = format
                return descriptor
            }
            func makeSpriteDescriptor(fragment: String, format: MTLPixelFormat) throws -> MTL4RenderPipelineDescriptor {
                let descriptor = MTL4RenderPipelineDescriptor()
                descriptor.vertexFunctionDescriptor = try function("sprite_vertex")
                descriptor.fragmentFunctionDescriptor = try function(fragment)
                descriptor.colorAttachments[0].pixelFormat = format
                descriptor.colorAttachments[0].blendingState = .enabled
                descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
                descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
                descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
                descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
                return descriptor
            }
            func renderPipeline(_ descriptor: MTL4RenderPipelineDescriptor) throws -> any MTLRenderPipelineState {
                if let taskOptions {
                    return try compileCompiler.makeRenderPipelineState(descriptor: descriptor, compilerTaskOptions: taskOptions)
                }
                return try compileCompiler.makeRenderPipelineState(descriptor: descriptor)
            }

            let pipelines = Pipelines(
                sharpen: try compute("contrastAdaptiveSharpening"),
                sharpenHDR: try compute("contrastAdaptiveSharpeningHDR"),
                fxaa: try compute("fxaa"),
                fxaaHDR: try compute("fxaaHDR"),
                smaaEdges: try compute("smaaEdgeDetection"),
                smaaEdgesHDR: try compute("smaaEdgeDetectionHDR"),
                smaaWeights: try compute("smaaBlendingWeights"),
                smaaBlend: try compute("smaaBlend"),
                luma: try compute("bgraToLuma"),
                lumaHDR: try compute("bgraToLumaHDR"),
                copyMotion: try compute("copyMotionField"),
                despeckle: try compute("despeckleMotion"),
                globalMotion: try compute("globalMotion"),
                stabilityBlend: try compute("blendTowardCaptures"),
                stabilityBlendHDR: try compute("blendTowardCapturesHDR"),
                stabilityBlendFromYUV: try compute("blendTowardCapturesFromYUV"),
                stabilityBlendFromYUVResampled: try compute("blendTowardCapturesFromYUVResampled"),
                convertTo420: try compute("bgraTo420"),
                convertTo420Resampled: try compute("bgraTo420Resampled"),
                demagnifyNearest: try compute("demagnifyNearest"),
                demagnifyBilinear: try compute("demagnifyBilinear"),
                demagnifyBilinearHDR: try compute("demagnifyBilinearHDR"),
                present: try renderPipeline(try makePresentDescriptor(fragment: "present_fragment", format: .bgra8Unorm)),
                presentHDR: try renderPipeline(try makePresentDescriptor(fragment: "present_fragment", format: .rgba16Float)),
                presentNearest: try renderPipeline(try makePresentDescriptor(fragment: "present_fragment_nearest", format: .bgra8Unorm)),
                presentNearestHDR: try renderPipeline(try makePresentDescriptor(fragment: "present_fragment_nearest", format: .rgba16Float)),
                sprite: try renderPipeline(try makeSpriteDescriptor(fragment: "sprite_fragment", format: .bgra8Unorm)),
                spriteHDR: try renderPipeline(try makeSpriteDescriptor(fragment: "sprite_fragment_hdr", format: .rgba16Float)))

            if let serializer, let archiveURL {
                Self.persistArchive(serializer, to: archiveURL)
            }

            return .success(GPUContext(device: device, compiler: runtimeCompiler, pipelines: pipelines, reports: reports,
                                       capture: capture, interpolation: interpolation, render: render))
        } catch let error as MGError {
            return .failure(error)
        } catch {
            return .failure(.pipelineSetupFailed("\(error)"))
        }
    }

    private static func pipelineArchiveURL(device: any MTLDevice, libraryURL: URL?) -> URL? {
        guard let directory = MetalCache.pipelineCacheDirectory else { return nil }
        var hasher = SHA256()
        hasher.update(data: Data("mg-mtl4-pipelines-v1\0".utf8))
        hasher.update(data: Data("\(device.name)\0\(device.registryID)\0".utf8))
        hasher.update(data: Data("\(ProcessInfo.processInfo.operatingSystemVersionString)\0".utf8))
        if let libraryURL, let data = try? Data(contentsOf: libraryURL, options: .mappedIfSafe) {
            hasher.update(data: data)
        } else {
            let info = Bundle.main.infoDictionary
            let version = "\(info?["CFBundleShortVersionString"] as? String ?? "")-\(info?["CFBundleVersion"] as? String ?? "")"
            hasher.update(data: Data(version.utf8))
            if let execPath = Bundle.main.executablePath,
               let attrs = try? FileManager.default.attributesOfItem(atPath: execPath) {
                let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
                let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
                hasher.update(data: Data("\(size)-\(mtime)".utf8))
            }
        }
        let hex = hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
        return directory.appendingPathComponent("pipelines-\(hex).mtlarc")
    }

    private static func persistArchive(_ serializer: any MTL4PipelineDataSetSerializer, to url: URL) {
        let fm = FileManager.default
        let directory = url.deletingLastPathComponent()
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            if let entries = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
                for entry in entries where entry.pathExtension == "mtlarc" && entry != url {
                    try? fm.removeItem(at: entry)
                }
            }
            let staging = directory.appendingPathComponent(".\(url.lastPathComponent).tmp.\(UUID().uuidString)")
            defer { try? fm.removeItem(at: staging) }
            try serializer.serializeAsArchiveAndFlush(url: staging)
            if fm.fileExists(atPath: url.path) {
                _ = try fm.replaceItemAt(url, withItemAt: staging)
            } else {
                try fm.moveItem(at: staging, to: url)
            }
        } catch {
            // Cache persistence is best-effort; read-only environments continue normally.
        }
    }

    /// Pixel format used for uploaded sRGB HUD textures.
    static let hudPixelFormat: MTLPixelFormat = .bgra8Unorm

    static func pixelFormat(hdr: Bool) -> MTLPixelFormat {
        hdr ? .rgba16Float : .bgra8Unorm
    }

    // MARK: - Textures

    /// Returns `texture` if it already has this shape, otherwise a fresh private texture of
    /// that shape. Validity is checked against the texture's own dimensions rather than a
    /// shadow copy, so there is no second source of truth to drift out of sync.
    func ensureTexture(_ texture: inout (any MTLTexture)?, width: Int, height: Int,
                       pixelFormat: MTLPixelFormat = .bgra8Unorm,
                       usage: MTLTextureUsage = [.shaderRead, .shaderWrite]) -> (any MTLTexture)? {
        if let texture, texture.width == width, texture.height == height, texture.pixelFormat == pixelFormat {
            return texture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pixelFormat,
                                                                  width: width, height: height, mipmapped: false)
        descriptor.usage = usage
        descriptor.storageMode = .private
        texture = device.makeTexture(descriptor: descriptor)
        return texture
    }

    /// A MetalFX spatial scaler for this exact shape, built once and reused. The capture path and
    /// the render path each keep their own cache because they run on different threads, but the
    /// construction is identical. Validity is checked against the scaler's own reported
    /// dimensions, so there is no shadow copy to drift out of sync with it.
    func ensureSpatialScaler(_ cache: inout (any MTL4FXSpatialScaler)?,
                             inputWidth: Int, inputHeight: Int,
                             outputWidth: Int, outputHeight: Int,
                             pixelFormat: MTLPixelFormat = .bgra8Unorm) -> (any MTL4FXSpatialScaler)? {
        if let scaler = cache,
           scaler.inputWidth == inputWidth, scaler.inputHeight == inputHeight,
           scaler.outputWidth == outputWidth, scaler.outputHeight == outputHeight,
           scaler.colorTextureFormat == pixelFormat, scaler.outputTextureFormat == pixelFormat {
            return scaler
        }
        let descriptor = MTLFXSpatialScalerDescriptor()
        descriptor.inputWidth = inputWidth
        descriptor.inputHeight = inputHeight
        descriptor.outputWidth = outputWidth
        descriptor.outputHeight = outputHeight
        descriptor.colorTextureFormat = pixelFormat
        descriptor.outputTextureFormat = pixelFormat
        // Captures in 8-bit sRGB/Display P3 use perceptual mode; 16-bit extended-linear HDR uses HDR tone-mapping.
        descriptor.colorProcessingMode = pixelFormat == .rgba16Float ? .hdr : .perceptual
        cache = descriptor.makeSpatialScaler(device: device, compiler: compiler)
        return cache
    }

    /// Encodes a MetalFX spatial upscale of `input` into `output` on `command`, between its passes.
    func encodeUpscale(_ scaler: any MTL4FXSpatialScaler, from input: any MTLTexture, to output: any MTLTexture,
                       on command: GPUCommand) {
        command.endComputePassIfOpen()
        command.use(input)
        command.use(output)
        scaler.colorTexture = input
        scaler.outputTexture = output
        scaler.encode(commandBuffer: command.commandBuffer)
    }

    /// Drops cached residency entries across all lanes when a capture session ends.
    func clearResidencies() {
        capture.clearResidencies()
        interpolation.clearResidencies()
        render.clearResidencies()
    }

    /// Threadgroup shape for a per-pixel kernel: as wide as the hardware's SIMD width, as tall
    /// as the pipeline allows. The shape was swept from 8x8 to 128x2 and moves the time by no
    /// more than measurement noise, so the hardware's own preference stands.
    func dispatch(_ pipeline: any MTLComputePipelineState, on pass: ComputePass, width: Int, height: Int) {
        let w = pipeline.threadExecutionWidth
        let h = pipeline.maxTotalThreadsPerThreadgroup / w
        pass.dispatchThreadgroups(MTLSize(width: (width + w - 1) / w, height: (height + h - 1) / h, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }
}
