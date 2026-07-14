#pragma once

#include <filesystem>
#include <string>

namespace MacApp::Wallpaper {

enum class ProjectKind {
    Scene,
    Video,
    Web,
};

struct ProjectDescriptor {
    ProjectKind kind = ProjectKind::Scene;
    std::filesystem::path projectJsonPath;
    std::filesystem::path rootDirectory;
    std::filesystem::path contentPath;
    std::string title;
};

// Reads the small, public project.json envelope before a backend is selected.
// Scene payload parsing remains owned by SceneRuntime; video payload validation
// lives here so it can be reused without pulling scene-loader dependencies into
// the AVFoundation presentation backend.
ProjectDescriptor loadProjectDescriptor(const std::filesystem::path& projectJsonPath);

const char* projectKindName(ProjectKind kind);

} // namespace MacApp::Wallpaper
