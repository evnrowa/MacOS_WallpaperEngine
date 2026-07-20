import Foundation

enum AppSettingKey {
    static let assetsDirectoryPath = "scene_macos.assetsDirectoryPath"
    static let wallpaperProjectPaths = "scene_macos.wallpaperProjectPaths"
    static let lastAppliedProjectPath = "scene_macos.lastAppliedProjectPath"
    static let lastSelectedProjectPath = "scene_macos.lastSelectedProjectPath"
    static let metalfxEnabled = "scene_macos.metalfxEnabled"
    static let metalfxMode = "scene_macos.metalfxMode"
    static let metalfxPolicy = "scene_macos.metalfxPolicy.v1"
    static let metalfxScale = "scene_macos.metalfxScale"
    static let maxFps = "scene_macos.maxFps"
    static let adaptiveFrameRateEnabled = "scene_macos.adaptiveFrameRateEnabled"
    static let outputScalingMode = "scene_macos.outputScalingMode"
    static let aggressiveOptimizationEnabled = "scene_macos.aggressiveOptimizationEnabled"
    static let dynamicDistortionQuality = "scene_macos.dynamicDistortionQuality"
    static let maskBoundaryReconstructionQuality = "scene_macos.maskBoundaryReconstructionQuality"
    static let antiAliasingSampleCount = "scene_macos.antiAliasingSampleCount"
    static let webRenderScale = "scene_macos.webRenderScale"
    static let frameInterpolationEnabled = "scene_macos.frameInterpolationEnabled"
    static let shaderMotionInjectionEnabled = "scene_macos.shaderMotionInjectionEnabled"
    static let dynamicResolutionEnabled = "scene_macos.dynamicResolutionEnabled"
    static let loadActionDontCareEnabled = "scene_macos.loadActionDontCareEnabled"
    static let godraysSamplePairingEnabled = "scene_macos.godraysSamplePairingEnabled"
    static let deferredFinalRoiEnabled = "scene_macos.deferredFinalRoiEnabled"
    static let lazyImagePingRtsEnabled = "scene_macos.lazyImagePingRtsEnabled"
    static let puppetEffectCompactionEnabled = "scene_macos.puppetEffectCompactionEnabled"
    static let puppetSparseTemporalEffectsEnabled =
        "scene_macos.puppetSparseTemporalEffectsEnabled.v2"
    static let textSupersamplingEnabled = "scene_macos.textSupersamplingEnabled"
    static let systemAudioCaptureAuthorizedHint = "scene_macos.systemAudioCaptureAuthorizedHint"
}

enum AppSettingsStore {
    private static let defaults = UserDefaults.standard

    static func url(forKey key: String) -> URL? {
        guard let path = defaults.string(forKey: key), !path.isEmpty else { return nil }
        return URL(fileURLWithPath: path)
    }

    static func bool(forKey key: String, fallback: Bool) -> Bool {
        guard defaults.object(forKey: key) != nil else { return fallback }
        return defaults.bool(forKey: key)
    }

    static func int(forKey key: String, fallback: Int) -> Int {
        guard defaults.object(forKey: key) != nil else { return fallback }
        return defaults.integer(forKey: key)
    }

    static func double(forKey key: String, fallback: Double) -> Double {
        guard defaults.object(forKey: key) != nil else { return fallback }
        return defaults.double(forKey: key)
    }

    static func setURL(_ url: URL?, forKey key: String) {
        if let url {
            defaults.set(url.standardizedFileURL.path, forKey: key)
        } else {
            defaults.removeObject(forKey: key)
        }
    }
}
