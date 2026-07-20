import AppKit
import Combine
import CoreServices
import Foundation

final class PrivacyPermissionManager: ObservableObject {
    @Published private(set) var items: [PrivacyPermissionItem] = []

    private struct AutomationTarget {
        let name: String
        let bundleIdentifier: String
        let required: Bool
    }

    private enum SettingsPane {
        case systemAudioRecording
        case automation

        var anchor: String {
            switch self {
            case .systemAudioRecording: return "Privacy_ScreenCapture"
            case .automation: return "Privacy_Automation"
            }
        }
    }

    private static let mediaAutomationTargets: [AutomationTarget] = [
        AutomationTarget(name: "Apple Music", bundleIdentifier: "com.apple.Music", required: true),
        AutomationTarget(name: "Spotify", bundleIdentifier: "com.spotify.client", required: false),
    ]

    func refresh() {
        items = [
            systemAudioCapturePermissionItem(),
            mediaAutomationPermissionItem(),
        ]
    }

    func request(_ id: PrivacyPermissionID) {
        switch id {
        case .systemAudioCapture:
            requestSystemAudioCapturePermission()
        case .mediaAutomation:
            requestMediaAutomationPermission()
        }
    }

    private func systemAudioCapturePermissionItem() -> PrivacyPermissionItem {
        if #available(macOS 14.2, *) {
            let authorizedHint = AppSettingsStore.bool(
                forKey: AppSettingKey.systemAudioCaptureAuthorizedHint,
                fallback: false
            )
            return PrivacyPermissionItem(
                id: .systemAudioCapture,
                title: "系统音频录制",
                detail: authorizedHint
                    ? "音频可视化已成功启动过系统音频采集。"
                    : "音频可视化使用 Core Audio tap 采集系统输出音频，需要系统音频录制权限。",
                systemImage: "waveform",
                state: authorizedHint ? .authorized : .needsAuthorization
            )
        }

        return PrivacyPermissionItem(
            id: .systemAudioCapture,
            title: "系统音频录制",
            detail: "需要 macOS 14.2 或更高版本；当前系统不启用屏幕录制兼容模式。",
            systemImage: "waveform",
            state: .unavailable
        )
    }

    private func mediaAutomationPermissionItem() -> PrivacyPermissionItem {
        let targets = installedMediaAutomationTargets()
        guard !targets.isEmpty else {
            return PrivacyPermissionItem(
                id: .mediaAutomation,
                title: "Apple Music / 媒体控制",
                detail: "未找到可读取当前播放状态的媒体 App。",
                systemImage: "music.note",
                state: .unavailable
            )
        }

        let statuses = targets.map { target in
            (target: target, status: automationPermissionStatus(for: target.bundleIdentifier, prompt: false))
        }
        let targetNames = targets.map(\.name).joined(separator: " / ")
        if statuses.allSatisfy({ $0.status == noErr }) {
            return PrivacyPermissionItem(
                id: .mediaAutomation,
                title: "Apple Music / 媒体控制",
                detail: "可读取 \(targetNames) 的当前播放与封面。",
                systemImage: "music.note",
                state: .authorized
            )
        }

        let needsPrompt = statuses.contains { $0.status == errAEEventWouldRequireUserConsent }
        let blockedTargets = statuses
            .filter { $0.status != noErr && $0.status != errAEEventWouldRequireUserConsent }
            .map(\.target.name)
        if !blockedTargets.isEmpty && !needsPrompt {
            return PrivacyPermissionItem(
                id: .mediaAutomation,
                title: "Apple Music / 媒体控制",
                detail: "\(blockedTargets.joined(separator: " / ")) 自动化权限已被拒绝，请在系统设置中允许。",
                systemImage: "music.note",
                state: .denied
            )
        }

        return PrivacyPermissionItem(
            id: .mediaAutomation,
            title: "Apple Music / 媒体控制",
            detail: "需要允许本应用访问 \(targetNames)，用于读取当前播放曲目与封面。",
            systemImage: "music.note",
            state: .needsAuthorization
        )
    }

    private func requestSystemAudioCapturePermission() {
        openSettingsPane(.systemAudioRecording)
        refresh()
    }

    private func requestMediaAutomationPermission() {
        let targets = installedMediaAutomationTargets()
        guard !targets.isEmpty else {
            refresh()
            return
        }

        for target in targets {
            _ = automationPermissionStatus(for: target.bundleIdentifier, prompt: true)
        }
        refresh()
        if !mediaAutomationIsAuthorized(targets: targets) {
            openSettingsPane(.automation)
        }
    }

    private func installedMediaAutomationTargets() -> [AutomationTarget] {
        Self.mediaAutomationTargets.filter { target in
            target.required || NSWorkspace.shared.urlForApplication(
                withBundleIdentifier: target.bundleIdentifier
            ) != nil
        }
    }

    private func mediaAutomationIsAuthorized(targets: [AutomationTarget]) -> Bool {
        targets.allSatisfy { target in
            automationPermissionStatus(for: target.bundleIdentifier, prompt: false) == noErr
        }
    }

    private func automationPermissionStatus(
        for bundleIdentifier: String,
        prompt: Bool
    ) -> OSStatus {
        var target = AEAddressDesc()
        let createStatus = bundleIdentifier.withCString { pointer in
            AECreateDesc(
                DescType(typeApplicationBundleID),
                pointer,
                bundleIdentifier.lengthOfBytes(using: .utf8),
                &target
            )
        }
        guard createStatus == noErr else { return OSStatus(createStatus) }
        defer { AEDisposeDesc(&target) }

        return AEDeterminePermissionToAutomateTarget(
            &target,
            AEEventClass(typeWildCard),
            AEEventID(typeWildCard),
            prompt
        )
    }

    private func openSettingsPane(_ pane: SettingsPane) {
        guard let url = URL(
            string: "x-apple.systempreferences:com.apple.preference.security?\(pane.anchor)"
        ) else { return }
        NSWorkspace.shared.open(url)
    }
}
