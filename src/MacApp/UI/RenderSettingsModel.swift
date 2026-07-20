import Combine
import Foundation

final class RenderSettingsModel: ObservableObject {
    @Published var metalfxPolicy: MetalFXPolicy
    @Published var metalfxScale: Double
    @Published var maxFps: Double
    @Published var adaptiveFrameRateEnabled: Bool
    @Published var outputScalingMode: OutputScalingMode
    @Published var aggressiveOptimizationEnabled: Bool
    @Published var dynamicDistortionQuality: DynamicDistortionQuality
    @Published var maskBoundaryReconstructionQuality: MaskBoundaryReconstructionQuality
    @Published var antiAliasingMode: AntiAliasingMode
    @Published var webRenderScale: WebRenderScale
    @Published var frameInterpolationEnabled: Bool
    @Published var shaderMotionInjectionEnabled: Bool
    @Published var dynamicResolutionEnabled: Bool
    @Published var loadActionDontCareEnabled: Bool
    @Published var godraysSamplePairingEnabled: Bool
    @Published var deferredFinalRoiEnabled: Bool
    @Published var lazyImagePingRtsEnabled: Bool
    @Published var puppetEffectCompactionEnabled: Bool
    @Published var puppetSparseTemporalEffectsEnabled: Bool
    @Published var textSupersamplingEnabled: Bool

    let frameInterpolationAvailable: Bool
    @Published private(set) var currentSceneHasVideo: Bool

    private let controller: SceneAppController

    init(controller: SceneAppController) {
        self.controller = controller

        let defaults = UserDefaults.standard
        let hasStoredMetalFXPolicy = defaults.object(forKey: AppSettingKey.metalfxPolicy) != nil
        let hasLegacyMetalFXEnabled = defaults.object(forKey: AppSettingKey.metalfxEnabled) != nil
        let hasLegacyMetalFXMode = defaults.object(forKey: AppSettingKey.metalfxMode) != nil
        let initialMetalFXPolicy: MetalFXPolicy
        if hasStoredMetalFXPolicy {
            let raw = AppSettingsStore.int(
                forKey: AppSettingKey.metalfxPolicy,
                fallback: MetalFXPolicy.automatic.rawValue
            )
            initialMetalFXPolicy = MetalFXPolicy(rawValue: raw) ?? .automatic
        } else if hasLegacyMetalFXEnabled || hasLegacyMetalFXMode {
            let legacyEnabled = AppSettingsStore.bool(
                forKey: AppSettingKey.metalfxEnabled,
                fallback: false
            )
            let legacyMode = AppSettingsStore.int(
                forKey: AppSettingKey.metalfxMode,
                fallback: 0
            )
            // The old model forced Temporal on even if the persisted enabled
            // bit was false, so preserve that exact effective behavior.
            if legacyMode == 1 {
                initialMetalFXPolicy = .temporal
            } else {
                initialMetalFXPolicy = legacyEnabled ? .spatial : .native
            }
        } else {
            initialMetalFXPolicy = .automatic
        }

        self.metalfxPolicy = initialMetalFXPolicy
        self.metalfxScale = AppSettingsStore.double(
            forKey: AppSettingKey.metalfxScale,
            fallback: Double(controller.currentMetalfxScale())
        )
        self.maxFps = AppSettingsStore.double(
            forKey: AppSettingKey.maxFps,
            fallback: controller.currentMaxFps()
        )
        self.adaptiveFrameRateEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.adaptiveFrameRateEnabled,
            fallback: controller.isAdaptiveFrameRateEnabled()
        )
        let outputScalingRaw = AppSettingsStore.int(
            forKey: AppSettingKey.outputScalingMode,
            fallback: Int(controller.currentOutputScalingMode())
        )
        self.outputScalingMode = OutputScalingMode(rawValue: outputScalingRaw) ?? .cover
        self.aggressiveOptimizationEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.aggressiveOptimizationEnabled,
            fallback: controller.isAggressiveOptimizationEnabled()
        )
        let dynamicQualityRaw = AppSettingsStore.int(
            forKey: AppSettingKey.dynamicDistortionQuality,
            fallback: Int(controller.currentDynamicDistortionQuality())
        )
        self.dynamicDistortionQuality = DynamicDistortionQuality(rawValue: dynamicQualityRaw) ?? .off
        let maskBoundaryQualityRaw = AppSettingsStore.int(
            forKey: AppSettingKey.maskBoundaryReconstructionQuality,
            fallback: Int(controller.currentMaskBoundaryReconstructionQuality())
        )
        self.maskBoundaryReconstructionQuality =
            MaskBoundaryReconstructionQuality(rawValue: maskBoundaryQualityRaw) ?? .off
        let aaSampleCount = AppSettingsStore.int(
            forKey: AppSettingKey.antiAliasingSampleCount,
            fallback: Int(controller.currentAntiAliasingSampleCount())
        )
        self.antiAliasingMode = AntiAliasingMode(rawValue: aaSampleCount) ?? .off
        let storedWebRenderScale = ProcessInfo.processInfo.environment["SCENE_WEB_RENDER_SCALE"]
            .flatMap(Double.init) ?? AppSettingsStore.double(
                forKey: AppSettingKey.webRenderScale,
                fallback: controller.currentWebRenderScale()
            )
        self.webRenderScale = WebRenderScale.allCases.min {
            abs($0.rawValue - storedWebRenderScale) < abs($1.rawValue - storedWebRenderScale)
        } ?? .balanced
        self.frameInterpolationAvailable = controller.isFrameInterpolationAvailable()
        let storedFrameInterpolationEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.frameInterpolationEnabled,
            fallback: controller.isFrameInterpolationEnabled()
        )
        self.frameInterpolationEnabled = initialMetalFXPolicy == .automatic
            ? false
            : storedFrameInterpolationEnabled
        self.shaderMotionInjectionEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.shaderMotionInjectionEnabled,
            fallback: initialMetalFXPolicy == .temporal || controller.isShaderMotionInjectionEnabled()
        )
        let storedDynamicResolutionEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.dynamicResolutionEnabled,
            fallback: controller.isDynamicResolutionEnabled()
        )
        self.dynamicResolutionEnabled = initialMetalFXPolicy.usesManualScale
            ? storedDynamicResolutionEnabled
            : false
        self.loadActionDontCareEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.loadActionDontCareEnabled,
            fallback: controller.isLoadActionDontCareEnabled()
        )
        self.godraysSamplePairingEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.godraysSamplePairingEnabled,
            fallback: controller.isGodraysSamplePairingEnabled()
        )
        self.deferredFinalRoiEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.deferredFinalRoiEnabled,
            fallback: controller.isDeferredFinalRoiEnabled()
        )
        self.lazyImagePingRtsEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.lazyImagePingRtsEnabled,
            fallback: controller.isLazyImagePingRtsEnabled()
        )
        self.puppetEffectCompactionEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.puppetEffectCompactionEnabled,
            fallback: true
        )
        self.puppetSparseTemporalEffectsEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.puppetSparseTemporalEffectsEnabled,
            // Fresh GUI installs default ON: at the 3024x1964 desktop target,
            // avoided GPU pixel-pass work carries more weight than the small
            // CPU scheduling tail. An explicitly stored user choice still wins.
            fallback: true
        )
        self.textSupersamplingEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.textSupersamplingEnabled,
            fallback: controller.isTextSupersamplingEnabled()
        )
        self.currentSceneHasVideo = controller.currentSceneHasVideo()
        Self.persistMetalFXPolicy(initialMetalFXPolicy)
    }

    func activate() {
        applyToController()
    }

    func update() {
        if !metalfxPolicy.usesManualScale {
            dynamicResolutionEnabled = false
        }
        if metalfxPolicy == .automatic {
            frameInterpolationEnabled = false
        }
        applyToController()
        persist()
    }

    func applyMetalFXPolicySelection() {
        if !metalfxPolicy.usesManualScale {
            dynamicResolutionEnabled = false
        }
        if metalfxPolicy == .automatic {
            frameInterpolationEnabled = false
        } else if metalfxPolicy == .temporal {
            shaderMotionInjectionEnabled = true
        }
        update()
    }

    func refreshSceneState() {
        currentSceneHasVideo = controller.currentSceneHasVideo()
        frameInterpolationEnabled = controller.isFrameInterpolationEnabled()
    }

    private func applyToController() {
        let effectiveMetalFXScale = metalfxPolicy == .automatic ? 0.75 : metalfxScale
        controller.updateRenderOptions(
            withMaxFps: maxFps,
            adaptiveFrameRate: adaptiveFrameRateEnabled,
            metalfxScale: Float(effectiveMetalFXScale),
            metalfxPolicy: metalfxPolicy.rawValue,
            outputScalingMode: outputScalingMode.rawValue,
            aggressiveOptimization: aggressiveOptimizationEnabled,
            dynamicDistortionQuality: dynamicDistortionQuality.rawValue,
            maskBoundaryReconstructionQuality: maskBoundaryReconstructionQuality.rawValue,
            antiAliasingSampleCount: antiAliasingMode.sampleCount,
            frameInterpolation: frameInterpolationEnabled,
            shaderMotionInjection: shaderMotionInjectionEnabled,
            dynamicResolution: dynamicResolutionEnabled,
            loadActionDontCare: loadActionDontCareEnabled,
            godraysSamplePairing: godraysSamplePairingEnabled,
            deferredFinalRoi: deferredFinalRoiEnabled,
            lazyImagePingRts: lazyImagePingRtsEnabled,
            puppetEffectCompaction: puppetEffectCompactionEnabled,
            puppetSparseTemporalEffects: puppetSparseTemporalEffectsEnabled,
            textSupersampling: textSupersamplingEnabled
        )
        controller.setWebRenderScale(webRenderScale.rawValue)

        let effectiveMetalFXPolicy = MetalFXPolicy(
            rawValue: Int(controller.currentMetalFXPolicy())
        ) ?? .automatic
        if effectiveMetalFXPolicy != metalfxPolicy {
            metalfxPolicy = effectiveMetalFXPolicy
        }

        // The bridge may silently clear FI if the runtime gate or the
        // scene-video gate rejects it. Re-read the effective state so the
        // settings toggle reflects the renderer's real state.
        let effectiveFrameInterpolation = controller.isFrameInterpolationEnabled()
        if effectiveFrameInterpolation != frameInterpolationEnabled {
            frameInterpolationEnabled = effectiveFrameInterpolation
        }
    }

    private func persist() {
        Self.persistMetalFXPolicy(metalfxPolicy)
        let defaults = UserDefaults.standard
        defaults.set(metalfxScale, forKey: AppSettingKey.metalfxScale)
        defaults.set(maxFps, forKey: AppSettingKey.maxFps)
        defaults.set(adaptiveFrameRateEnabled, forKey: AppSettingKey.adaptiveFrameRateEnabled)
        defaults.set(outputScalingMode.rawValue, forKey: AppSettingKey.outputScalingMode)
        defaults.set(aggressiveOptimizationEnabled, forKey: AppSettingKey.aggressiveOptimizationEnabled)
        defaults.set(dynamicDistortionQuality.rawValue, forKey: AppSettingKey.dynamicDistortionQuality)
        defaults.set(
            maskBoundaryReconstructionQuality.rawValue,
            forKey: AppSettingKey.maskBoundaryReconstructionQuality
        )
        defaults.set(antiAliasingMode.sampleCount, forKey: AppSettingKey.antiAliasingSampleCount)
        defaults.set(webRenderScale.rawValue, forKey: AppSettingKey.webRenderScale)
        defaults.set(frameInterpolationEnabled, forKey: AppSettingKey.frameInterpolationEnabled)
        defaults.set(shaderMotionInjectionEnabled, forKey: AppSettingKey.shaderMotionInjectionEnabled)
        defaults.set(dynamicResolutionEnabled, forKey: AppSettingKey.dynamicResolutionEnabled)
        defaults.set(loadActionDontCareEnabled, forKey: AppSettingKey.loadActionDontCareEnabled)
        defaults.set(godraysSamplePairingEnabled, forKey: AppSettingKey.godraysSamplePairingEnabled)
        defaults.set(deferredFinalRoiEnabled, forKey: AppSettingKey.deferredFinalRoiEnabled)
        defaults.set(lazyImagePingRtsEnabled, forKey: AppSettingKey.lazyImagePingRtsEnabled)
        defaults.set(puppetEffectCompactionEnabled, forKey: AppSettingKey.puppetEffectCompactionEnabled)
        defaults.set(
            puppetSparseTemporalEffectsEnabled,
            forKey: AppSettingKey.puppetSparseTemporalEffectsEnabled
        )
        defaults.set(textSupersamplingEnabled, forKey: AppSettingKey.textSupersamplingEnabled)
    }

    private static func persistMetalFXPolicy(_ policy: MetalFXPolicy) {
        let defaults = UserDefaults.standard
        defaults.set(policy.rawValue, forKey: AppSettingKey.metalfxPolicy)

        // Keep a downgrade-safe mirror for builds that only understand the old
        // enabled + Spatial/Temporal pair. Auto intentionally degrades to
        // Native instead of forcing 0.75x Spatial on every wallpaper.
        switch policy {
        case .automatic, .native:
            defaults.set(false, forKey: AppSettingKey.metalfxEnabled)
            defaults.set(0, forKey: AppSettingKey.metalfxMode)
        case .spatial:
            defaults.set(true, forKey: AppSettingKey.metalfxEnabled)
            defaults.set(0, forKey: AppSettingKey.metalfxMode)
        case .temporal:
            defaults.set(true, forKey: AppSettingKey.metalfxEnabled)
            defaults.set(1, forKey: AppSettingKey.metalfxMode)
        }
    }
}
