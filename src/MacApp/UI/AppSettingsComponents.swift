import SwiftUI
import AppKit

// MARK: - Settings Sheet

/// Consistent, compact caption rendered under a setting control.
private struct SettingCaption: View {
    let lines: [String]
    let warning: Bool

    init(_ lines: [String], warning: Bool = false) {
        self.lines = lines
        self.warning = warning
    }

    init(_ line: String, warning: Bool = false) {
        self.init([line], warning: warning)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                Text(line)
            }
        }
        .font(.caption)
        .foregroundColor(warning ? .orange : .secondary)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private enum SettingsDestination: String, Hashable, CaseIterable {
    case generalDisplay
    case generalResources
    case performanceCore
    case performanceExperimental
    case privacyPermissions
    case advancedRenderer

    var title: String {
        switch self {
        case .generalDisplay: return "显示与帧率"
        case .generalResources: return "资源目录"
        case .performanceCore: return "基础优化"
        case .performanceExperimental: return "实验性"
        case .privacyPermissions: return "隐私权限"
        case .advancedRenderer: return "渲染诊断"
        }
    }

    var systemImage: String {
        switch self {
        case .generalDisplay: return "display"
        case .generalResources: return "folder"
        case .performanceCore: return "speedometer"
        case .performanceExperimental: return "flask"
        case .privacyPermissions: return "hand.raised"
        case .advancedRenderer: return "wrench.and.screwdriver"
        }
    }
}

private struct SettingsSidebar: View {
    @Binding var selection: SettingsDestination

    private let groups: [(String, [SettingsDestination])] = [
        ("常规", [.generalDisplay, .generalResources]),
        ("性能", [.performanceCore, .performanceExperimental]),
        ("权限", [.privacyPermissions]),
        ("高级", [.advancedRenderer]),
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ForEach(Array(groups.enumerated()), id: \.offset) { _, group in
                    VStack(alignment: .leading, spacing: 5) {
                        Text(group.0)
                            .font(.caption)
                            .fontWeight(.semibold)
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 10)

                        ForEach(group.1, id: \.self) { destination in
                            Button {
                                selection = destination
                            } label: {
                                HStack(spacing: 9) {
                                    Image(systemName: destination.systemImage)
                                        .font(.system(size: 13, weight: .medium))
                                        .frame(width: 18)
                                    Text(destination.title)
                                        .font(.system(size: 13, weight: .medium))
                                    Spacer(minLength: 0)
                                }
                                .foregroundColor(selection == destination ? .accentColor : .primary)
                                .padding(.horizontal, 10)
                                .frame(height: 32)
                                .background(
                                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                                        .fill(selection == destination
                                              ? Color.accentColor.opacity(0.14)
                                              : Color.clear)
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .padding(12)
        }
        .frame(width: 190)
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.55))
    }
}

private struct SettingsInfoButton: View {
    let lines: [String]
    let warning: Bool
    @State private var isPresented = false
    @State private var isPinned = false

    init(_ lines: [String], warning: Bool = false) {
        self.lines = lines
        self.warning = warning
    }

    init(_ line: String, warning: Bool = false) {
        self.init([line], warning: warning)
    }

    var body: some View {
        Button {
            isPinned.toggle()
            isPresented = isPinned
        } label: {
            Image(systemName: warning ? "exclamationmark.circle" : "info.circle")
                .font(.system(size: 13, weight: .medium))
                .foregroundColor(warning ? .orange : .secondary)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { inside in
            guard !isPinned else { return }
            isPresented = inside
        }
        .popover(isPresented: $isPresented, arrowEdge: .trailing) {
            VStack(alignment: .leading, spacing: 9) {
                Label(warning ? "注意" : "说明",
                      systemImage: warning ? "exclamationmark.triangle.fill" : "info.circle.fill")
                    .font(.headline)
                    .foregroundColor(warning ? .orange : .accentColor)
                SettingCaption(lines, warning: warning)
            }
            .padding(14)
            .frame(width: 310, alignment: .leading)
        }
        .help("悬停查看说明；点击可保持展开")
        .onChange(of: isPresented) { visible in
            if !visible {
                isPinned = false
            }
        }
    }
}

private struct SettingsControlRow<Control: View>: View {
    let title: String
    let info: [String]?
    let warning: Bool
    let control: Control

    init(_ title: String,
         info: [String]? = nil,
         warning: Bool = false,
         @ViewBuilder control: () -> Control) {
        self.title = title
        self.info = info
        self.warning = warning
        self.control = control()
    }

    init(_ title: String,
         info: String,
         warning: Bool = false,
         @ViewBuilder control: () -> Control) {
        self.init(title, info: [info], warning: warning, control: control)
    }

    var body: some View {
        HStack(spacing: 12) {
            Text(title)
                .font(.body)
            Spacer(minLength: 18)
            control
            if let info {
                SettingsInfoButton(info, warning: warning)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
    }
}

private struct SettingsCard<Content: View>: View {
    let title: String
    let badge: String?
    let content: Content

    init(_ title: String,
         badge: String? = nil,
         @ViewBuilder content: () -> Content) {
        self.title = title
        self.badge = badge
        self.content = content()
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Text(title)
                    .font(.subheadline)
                    .fontWeight(.semibold)
                if let badge {
                    Text(badge)
                        .font(.caption2)
                        .fontWeight(.semibold)
                        .foregroundColor(.orange)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.orange.opacity(0.13)))
                }
                Spacer()
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 11)

            Divider()
            content
        }
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor).opacity(0.72))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
    }
}

private struct SettingsExperimentalNotice: View {
    var body: some View {
        HStack(alignment: .top, spacing: 11) {
            Image(systemName: "flask.fill")
                .foregroundColor(.orange)
                .font(.system(size: 16, weight: .semibold))
                .frame(width: 22)
            VStack(alignment: .leading, spacing: 3) {
                Text("自动优化默认启用")
                    .font(.subheadline)
                    .fontWeight(.semibold)
                Text("MetalFX 自动档按完整链路测速选择；Puppet 组件特效压缩与稀疏时空特效默认启用，但只接受通过各自门禁的计划，失败时回退原路径。")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(13)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Color.orange.opacity(0.08))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(Color.orange.opacity(0.18), lineWidth: 1)
        )
    }
}

struct SettingsSheet: View {
    @ObservedObject var model: AppViewModel
    @ObservedObject var renderSettings: RenderSettingsModel
    @State private var selection: SettingsDestination = .generalDisplay
    @State private var fpsDraft: Double = 60
    @State private var fpsEditing: Bool = false
    @State private var metalfxDraft: Double = 0.75
    @State private var metalfxEditing: Bool = false
    @State private var metalfxLastCommit: Date = .distantPast

    var body: some View {
        VStack(spacing: 0) {
            SheetHeader(title: "设置", systemImage: "gearshape") {
                model.dismissSheet()
            }

            Divider()
            HStack(spacing: 0) {
                SettingsSidebar(selection: $selection)
                Divider()
                selectedPage
            }
        }
        .frame(width: 860, height: 640)
        .onAppear {
            fpsDraft = renderSettings.maxFps
            metalfxDraft = renderSettings.metalfxPolicy == .automatic ? 0.75 : renderSettings.metalfxScale
            model.privacyPermissionManager.refresh()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            model.privacyPermissionManager.refresh()
        }
        .onChange(of: renderSettings.maxFps) { newValue in
            if !fpsEditing {
                fpsDraft = newValue
            }
        }
        .onChange(of: renderSettings.metalfxScale) { newValue in
            if !metalfxEditing {
                metalfxDraft = renderSettings.metalfxPolicy == .automatic ? 0.75 : newValue
            }
        }
        .onChange(of: renderSettings.metalfxPolicy) { newValue in
            if !metalfxEditing {
                metalfxDraft = newValue == .automatic ? 0.75 : renderSettings.metalfxScale
            }
        }
        .onChange(of: metalfxDraft) { newValue in
            guard metalfxEditing else { return }
            let now = Date()
            if now.timeIntervalSince(metalfxLastCommit) >= 0.1 {
                metalfxLastCommit = now
                let rounded = roundedValue(newValue, step: 0.05)
                if rounded != renderSettings.metalfxScale {
                    renderSettings.metalfxScale = rounded
                    renderSettings.update()
                }
            }
        }
    }

    @ViewBuilder
    private var selectedPage: some View {
        switch selection {
        case .generalDisplay:
            generalDisplayPage
        case .generalResources:
            generalResourcesPage
        case .performanceCore:
            performanceCorePage
        case .performanceExperimental:
            performanceExperimentalPage
        case .privacyPermissions:
            privacyPermissionsPage
        case .advancedRenderer:
            advancedRendererPage
        }
    }

    private var generalDisplayPage: some View {
        settingsPage(
            title: "显示与帧率",
            subtitle: "控制画面适配、抗锯齿与渲染节奏。") {
            SettingsCard("显示") {
                SettingsControlRow("画面填充") {
                    Picker("", selection: $renderSettings.outputScalingMode) {
                        ForEach(OutputScalingMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 285)
                }
                .onChange(of: renderSettings.outputScalingMode) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow("抗锯齿") {
                    Picker("", selection: $renderSettings.antiAliasingMode) {
                        ForEach(AntiAliasingMode.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 285)
                }
                .onChange(of: renderSettings.antiAliasingMode) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "Web 清晰度",
                    info: [
                        "提高未适配 Retina 的 WebGL/Canvas 壁纸内部画布尺寸，减少放大锯齿。",
                        "• 省电：0.5×，保持旧版低功耗行为",
                        "• 平衡：0.75×，默认兼顾边缘质量和 GPU 负载",
                        "• 原生：1.0×，按显示器物理像素渲染",
                        "• 仅影响 Web 壁纸，不改变 Scene/Video 渲染管线",
                    ]) {
                    Picker("", selection: $renderSettings.webRenderScale) {
                        ForEach(WebRenderScale.allCases) { scale in
                            Text(scale.displayName).tag(scale)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 285)
                }
                .onChange(of: renderSettings.webRenderScale) { _ in
                    renderSettings.update()
                }
            }

            SettingsCard("帧率") {
                FpsSliderRow(renderSettings: renderSettings,
                             fpsDraft: $fpsDraft,
                             fpsEditing: $fpsEditing)
                    .padding(16)

                Divider().padding(.leading, 16)

                AdaptiveFrameRateRow(renderSettings: renderSettings, targetFps: fpsDraft)
            }
        }
    }

    private var generalResourcesPage: some View {
        settingsPage(
            title: "资源目录",
            subtitle: "管理 Wallpaper Engine 公共资源的查找位置。") {
            SettingsCard("assets 目录") {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 8) {
                        Image(systemName: model.assetsDirectoryIsValid
                              ? "folder.fill" : "folder.badge.questionmark")
                            .foregroundColor(model.assetsDirectoryIsValid ? .accentColor : .orange)
                            .font(.system(size: 18))
                        VStack(alignment: .leading, spacing: 3) {
                            Text(model.assetsDirectoryURL == nil ? "自动查找" : "自定义目录")
                                .fontWeight(.medium)
                            Text(model.assetsDirectoryDisplayText)
                                .font(.caption)
                                .foregroundColor(.secondary)
                                .lineLimit(3)
                                .truncationMode(.middle)
                                .textSelection(.enabled)
                        }
                        Spacer(minLength: 12)
                        Button("选择…") {
                            model.chooseAssetsDirectory()
                        }
                        .buttonStyle(.borderedProminent)

                        if model.assetsDirectoryURL != nil {
                            Button("恢复自动") {
                                model.clearAssetsDirectory()
                            }
                            .buttonStyle(.bordered)
                        }
                    }

                    if !model.assetsDirectoryIsValid {
                        Label("当前目录不存在，请重新选择。", systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundColor(.orange)
                    }
                }
                .padding(16)
            }
        }
    }

    private var performanceCorePage: some View {
        settingsPage(
            title: "基础优化",
            subtitle: "适合日常使用的稳定性能与画质选项。") {
            SettingsCard("渲染策略") {
                SettingsControlRow(
                    "静态图层缓存",
                    info: [
                        "静止图层只渲染一次并重复使用，可降低功耗与发热。",
                        "• 背景、装饰、静态树木等会被缓存",
                        "• 时间、鼠标、视差或脚本驱动的图层会自动保持逐帧渲染",
                    ]) {
                    Toggle("", isOn: $renderSettings.aggressiveOptimizationEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.aggressiveOptimizationEnabled) { _ in
                    renderSettings.update()
                }
            }

            SettingsCard("效果画质") {
                SettingsControlRow(
                    "内部渲染分辨率",
                    info: [
                        "降低特效与光效的内部渲染分辨率，换取更低的功耗与发热。",
                        "• 自动：短暂比较高/中画质，仅在确认更快时使用中画质",
                        "• 高：全分辨率；中：0.75×；低：0.5×",
                        "• 精细遮罩图层不会被此选项隐式降采样",
                    ]) {
                    Picker("", selection: $renderSettings.dynamicDistortionQuality) {
                        ForEach(DynamicDistortionQuality.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 300)
                }
                .onChange(of: renderSettings.dynamicDistortionQuality) { _ in
                    renderSettings.update()
                }
            }
        }
    }

    private var performanceExperimentalPage: some View {
        settingsPage(
            title: "实验性",
            subtitle: "MetalFX 自动档与两条 Puppet 特效优化路线默认启用。") {
            SettingsExperimentalNotice()

            SettingsCard("MetalFX", badge: "实验性") {
                SettingsControlRow(
                    "渲染策略",
                    info: [
                        "• 自动：比较完整原生链路与 0.75× 空域放大，仅在确认更快时启用 MetalFX",
                        "• 原生：始终按显示分辨率渲染，不运行 MetalFX",
                        "• 空域 / 时域：按下方手动倍率渲染并放大",
                        "• 时域模式依赖运动信息，透明和粒子内容可能产生重影",
                    ],
                    warning: true) {
                    Picker("", selection: $renderSettings.metalfxPolicy) {
                        ForEach(MetalFXPolicy.allCases) { policy in
                            Text(policy.displayName).tag(policy)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 320)
                }
                .onChange(of: renderSettings.metalfxPolicy) { _ in
                    renderSettings.applyMetalFXPolicySelection()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "内部倍率",
                    info: "数值越低，GPU 像素负载通常越小，但上采样痕迹也更容易出现。") {
                    HStack(spacing: 9) {
                        Slider(value: $metalfxDraft,
                               in: 0.5...1.0,
                               step: 0.05,
                               onEditingChanged: commitMetalFXScale)
                            .frame(width: 170)
                        Text(String(format: "%.2f", metalfxDraft))
                            .foregroundColor(.secondary)
                            .monospacedDigit()
                            .frame(width: 38, alignment: .trailing)
                    }
                    .disabled(!renderSettings.metalfxPolicy.usesManualScale || renderSettings.dynamicResolutionEnabled)
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "动态分辨率",
                    info: [
                        "根据实时负载自动升降内部分辨率，再超分回原生分辨率。",
                        "• 开启后接管内部倍率",
                        "• 不能与帧插值同时使用",
                    ],
                    warning: true) {
                    Toggle("", isOn: $renderSettings.dynamicResolutionEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .disabled(!renderSettings.metalfxPolicy.usesManualScale)
                }
                .onChange(of: renderSettings.dynamicResolutionEnabled) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "文字层超采样",
                    info: [
                        "文字 backing texture 与本地后处理按当前缩放倍率超采样。",
                        "• 图层仍按原顺序回贴，不改变遮挡关系",
                    ]) {
                    Toggle("", isOn: $renderSettings.textSupersamplingEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .disabled(!(renderSettings.metalfxPolicy.mayUpscale || renderSettings.dynamicResolutionEnabled))
                }
                .onChange(of: renderSettings.textSupersamplingEnabled) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "着色器运动向量",
                    info: "为支持的着色器效果生成运动向量，供时域 MetalFX 使用；不支持的路径会重置历史。",
                    warning: true) {
                    Toggle("", isOn: $renderSettings.shaderMotionInjectionEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .disabled(renderSettings.metalfxPolicy != .temporal)
                }
                .onChange(of: renderSettings.shaderMotionInjectionEnabled) { _ in
                    renderSettings.update()
                }

                if renderSettings.frameInterpolationAvailable {
                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "帧插值",
                        info: frameInterpolationInfo,
                        warning: true) {
                        Toggle("", isOn: $renderSettings.frameInterpolationEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .disabled(renderSettings.currentSceneHasVideo || renderSettings.metalfxPolicy == .automatic)
                    }
                    .onChange(of: renderSettings.frameInterpolationEnabled) { _ in
                        renderSettings.update()
                    }
                }
            }

            SettingsCard("特效优化", badge: "实验") {
                SettingsControlRow(
                    "Puppet 稀疏时空特效",
                    info: [
                        "在原始逻辑坐标中仅执行 dependency-safe 的 Puppet 组件局部 effect program，并跨帧复用未变化结果。",
                        "• 画质路线为 byte/pixel exact，不使用 packed UV 重映射",
                        "• time、audio、pointer、property 与 source 分别版本化；bone 变化只触发最终 skinning",
                        "• named target、history、未知 shader 或低收益计划会在发布前回退完整 effect 链",
                    ],
                    warning: true) {
                    Toggle("", isOn: $renderSettings.puppetSparseTemporalEffectsEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.puppetSparseTemporalEffectsEnabled) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "Puppet 组件特效压缩",
                    info: [
                        "将巨型 Puppet 图集中稀疏组件的特效域压缩到紧凑图集，减少每个 pass 的像素与带宽。",
                        "• 仅启用已登记并通过结构与误差门禁的效果图",
                        "• 直接从原纹理生成紧凑输入；任一门禁或资源失败会回退完整图集路径",
                        "• 当前候选允许极小的量化差异",
                    ],
                    warning: true) {
                    Toggle("", isOn: $renderSettings.puppetEffectCompactionEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.puppetEffectCompactionEnabled) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "精细遮罩特效",
                    info: [
                        "仅降低通过严格结构验证的模糊特效内部，遮罩边缘仍以全分辨率重建。",
                        "• 平衡：内部 0.75×；性能：内部 0.5×",
                        "• 属于有损优化；不支持的效果会自动回退到原路径",
                    ],
                    warning: true) {
                    Picker("", selection: $renderSettings.maskBoundaryReconstructionQuality) {
                        ForEach(MaskBoundaryReconstructionQuality.allCases) { mode in
                            Text(mode.displayName).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 245)
                }
                .onChange(of: renderSettings.maskBoundaryReconstructionQuality) { _ in
                    renderSettings.update()
                }

                Divider().padding(.leading, 16)

                SettingsControlRow(
                    "Godrays 采样合并",
                    info: [
                        "合并光束着色器的相邻采样，减少纹理读取。",
                        "• 与原版可能存在极轻微的光束差异",
                    ],
                    warning: true) {
                    Toggle("", isOn: $renderSettings.godraysSamplePairingEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.godraysSamplePairingEnabled) { _ in
                    renderSettings.update()
                }
            }

            SettingsCard("区域优化", badge: "实验性") {
                SettingsControlRow(
                    "最终效果 ROI",
                    info: [
                        "只在最终特效真正覆盖的区域运行重负载着色器。",
                        "• 接近无损，但鼠标、音频或瞬间扩散的效果仍需观察",
                    ],
                    warning: true) {
                    Toggle("", isOn: $renderSettings.deferredFinalRoiEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.deferredFinalRoiEnabled) { _ in
                    renderSettings.update()
                }
            }
        }
    }

    private var privacyPermissionsPage: some View {
        settingsPage(
            title: "隐私权限",
            subtitle: "查看系统授权状态，并跳转到对应的 macOS 设置。") {
            SettingsCard("系统权限") {
                PrivacyPermissionsSection(manager: model.privacyPermissionManager)
            }
        }
    }

    private var advancedRendererPage: some View {
        settingsPage(
            title: "渲染诊断",
            subtitle: "稳定的底层优化开关；通常不需要修改。") {
            SettingsCard("资源生命周期") {
                SettingsControlRow(
                    "按需创建图层中间缓冲",
                    info: "默认开启。直接绘制或没有特效的图层不会提前创建未使用的 ping-pong 缓冲。") {
                    Toggle("", isOn: $renderSettings.lazyImagePingRtsEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.lazyImagePingRtsEnabled) { _ in
                    renderSettings.update()
                }
            }

            SettingsCard("Render pass") {
                SettingsControlRow(
                    "首写初始化优化",
                    info: "默认开启。完整覆盖目标的首个 pass 使用 DontCare，避免不必要的 tile 清理；画面不应发生变化。") {
                    Toggle("", isOn: $renderSettings.loadActionDontCareEnabled)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }
                .onChange(of: renderSettings.loadActionDontCareEnabled) { _ in
                    renderSettings.update()
                }
            }
        }
    }

    private var frameInterpolationInfo: [String] {
        var lines = [
            "在真实渲染帧之间生成中间帧，可降低给定显示帧率下的场景渲染次数。",
            "• 上方“最高呈现帧率”是最终输出上限；设为 60 fps 时，FI 不会输出 120 fps",
            "• 透明、粒子和复杂特效可能产生重影，默认关闭",
        ]
        if renderSettings.currentSceneHasVideo {
            lines.append("• 当前壁纸含视频组件，已自动禁用")
        }
        if renderSettings.metalfxPolicy == .automatic {
            lines.append("• MetalFX 自动档下已禁用")
        }
        return lines
    }

    private func commitMetalFXScale(_ editing: Bool) {
        metalfxEditing = editing
        if !editing {
            guard renderSettings.metalfxPolicy.usesManualScale,
                  !renderSettings.dynamicResolutionEnabled else {
                metalfxDraft = renderSettings.metalfxPolicy == .automatic ? 0.75 : renderSettings.metalfxScale
                return
            }
            let rounded = roundedValue(metalfxDraft, step: 0.05)
            metalfxDraft = rounded
            if rounded != renderSettings.metalfxScale {
                renderSettings.metalfxScale = rounded
                renderSettings.update()
            }
        }
    }

    private func settingsPage<Content: View>(
        title: String,
        subtitle: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.title2)
                    .fontWeight(.semibold)
                Text(subtitle)
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 24)
            .padding(.top, 20)
            .padding(.bottom, 16)

            ScrollView {
                VStack(spacing: 14) {
                    content()
                }
                .padding(.horizontal, 24)
                .padding(.bottom, 24)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct PrivacyPermissionsSection: View {
    @ObservedObject var manager: PrivacyPermissionManager

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(manager.items.enumerated()), id: \.element.id) { index, permission in
                PrivacyPermissionRow(permission: permission) {
                    manager.request(permission.id)
                }
                if index < manager.items.count - 1 {
                    Divider().padding(.leading, 52)
                }
            }
        }
    }
}

private struct PrivacyPermissionRow: View {
    let permission: PrivacyPermissionItem
    let requestAuthorization: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: permission.systemImage)
                .font(.system(size: 16, weight: .semibold))
                .foregroundColor(statusColor)
                .frame(width: 22, height: 24)

            HStack(spacing: 4) {
                Text(permission.title)
                    .font(.body)
                SettingsInfoButton(permission.detail)
            }

            Spacer(minLength: 12)

            VStack(alignment: .trailing, spacing: 6) {
                PermissionStatusLabel(state: permission.state)
                if let actionTitle = permission.state.actionTitle {
                    Button(action: requestAuthorization) {
                        Label(actionTitle, systemImage: "arrow.up.forward.app")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            .frame(minWidth: 92, alignment: .trailing)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
    }

    private var statusColor: Color {
        switch permission.state {
        case .authorized: return .green
        case .needsAuthorization: return .orange
        case .denied: return .red
        case .unavailable: return .secondary
        }
    }
}

private struct PermissionStatusLabel: View {
    let state: PrivacyPermissionState

    var body: some View {
        Label(state.displayName, systemImage: systemImage)
            .font(.caption)
            .fontWeight(.semibold)
            .foregroundColor(color)
    }

    private var systemImage: String {
        switch state {
        case .authorized: return "checkmark.circle.fill"
        case .needsAuthorization: return "exclamationmark.circle.fill"
        case .denied: return "xmark.circle.fill"
        case .unavailable: return "minus.circle.fill"
        }
    }

    private var color: Color {
        switch state {
        case .authorized: return .green
        case .needsAuthorization: return .orange
        case .denied: return .red
        case .unavailable: return .secondary
        }
    }
}

private struct FpsSliderRow: View {
    @ObservedObject var renderSettings: RenderSettingsModel
    @Binding var fpsDraft: Double
    @Binding var fpsEditing: Bool
    @State private var lastCommit: Date = .distantPast

    // maxFps is the final presentation cap, not the source-render cap.
    // When FI is active, the actual GPU scene-render rate is roughly
    // fpsDraft / 2 because every second presented tick is synthesized.
    // Keep that distinction visible so "60 without FI" and
    // "30 real + 30 synthesized" are not mistaken for a failed FI path.
    private var fpsCaption: String {
        let target = Double(Int(fpsDraft.rounded()))
        var details: [String] = []
        if renderSettings.adaptiveFrameRateEnabled && target >= 60.0 {
            details.append("idle \(fpsDisplayText(target / 2.0))")
        }
        if renderSettings.frameInterpolationEnabled && renderSettings.frameInterpolationAvailable && !renderSettings.currentSceneHasVideo {
            details.append("FI 场景实渲 \(fpsDisplayText(target / 2.0)) fps")
        }
        let configured = fpsDisplayText(target)
        return details.isEmpty ? configured : "\(configured)   （\(details.joined(separator: " · "))）"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("最高呈现帧率")
                Spacer()
                Text(fpsCaption)
                    .foregroundColor(.secondary)
                    .monospacedDigit()
            }
            Slider(value: $fpsDraft, in: 15...120, onEditingChanged: { editing in
                fpsEditing = editing
                if !editing {
                    let rounded = Double(Int(fpsDraft.rounded()))
                    fpsDraft = rounded
                    if rounded != renderSettings.maxFps {
                        renderSettings.maxFps = rounded
                        renderSettings.update()
                    }
                }
            })
        }
        .onChange(of: fpsDraft) { newValue in
            guard fpsEditing else { return }
            let now = Date()
            if now.timeIntervalSince(lastCommit) >= 0.1 {
                lastCommit = now
                let rounded = Double(Int(newValue.rounded()))
                if rounded != renderSettings.maxFps {
                    renderSettings.maxFps = rounded
                    renderSettings.update()
                }
            }
        }
    }
}

private struct AdaptiveFrameRateRow: View {
    @ObservedObject var renderSettings: RenderSettingsModel
    let targetFps: Double

    private var roundedTarget: Double {
        Double(Int(targetFps.rounded()))
    }

    private var caption: [String] {
        guard roundedTarget >= 60.0 else {
            return ["仅当目标帧率至少为 60 fps 时生效；当前帧率不会触发自适应。"]
        }

        let idleFps = roundedTarget / 2.0
        var lines = [
            "连续 3 秒没有用户交互后，上限从 \(fpsDisplayText(roundedTarget)) 降至 \(fpsDisplayText(idleFps)) fps；交互后立即恢复。",
            "• 只降低帧率上限，不会改写上方配置，也不影响暂停与窗口遮挡策略",
        ]
        if renderSettings.frameInterpolationEnabled && renderSettings.frameInterpolationAvailable && !renderSettings.currentSceneHasVideo {
            lines.append("• 帧插值开启时，idle 阶段真实场景渲染约 \(fpsDisplayText(idleFps / 2.0)) fps")
        }
        return lines
    }

    var body: some View {
        SettingsControlRow(
            "自适应帧率",
            info: caption,
            warning: roundedTarget < 60.0) {
            Toggle("", isOn: $renderSettings.adaptiveFrameRateEnabled)
                .labelsHidden()
                .onChange(of: renderSettings.adaptiveFrameRateEnabled) { _ in
                    renderSettings.update()
                }
                .toggleStyle(.switch)
        }
    }
}

private func fpsDisplayText(_ value: Double) -> String {
    let rounded = value.rounded()
    if abs(value - rounded) < 0.0001 {
        return String(Int(rounded))
    }
    return String(format: "%.1f", value)
}
