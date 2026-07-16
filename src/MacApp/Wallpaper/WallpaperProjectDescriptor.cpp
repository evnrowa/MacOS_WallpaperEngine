#include "WallpaperProjectDescriptor.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace MacApp::Wallpaper {
namespace {

using JSON = nlohmann::json;

std::string normalizedType(const JSON& project) {
    const auto it = project.find("type");
    if (it == project.end() || !it->is_string()) {
        throw std::runtime_error("project.json 缺少字符串类型字段 type");
    }

    std::string type = it->get<std::string>();
    type.erase(type.begin(), std::find_if(type.begin(), type.end(), [](unsigned char ch) {
        return !std::isspace(ch);
    }));
    type.erase(std::find_if(type.rbegin(), type.rend(), [](unsigned char ch) {
        return !std::isspace(ch);
    }).base(), type.end());
    std::transform(type.begin(), type.end(), type.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return type;
}

bool isWithinRoot(const std::filesystem::path& root,
                  const std::filesystem::path& candidate) {
    const std::filesystem::path relative = candidate.lexically_relative(root);
    if (relative.empty() || relative.is_absolute()) return false;
    for (const auto& part : relative) {
        if (part == "..") return false;
    }
    return true;
}

std::filesystem::path resolveLocalContent(const JSON& project,
                                          const std::filesystem::path& root,
                                          const char* kind) {
    const auto it = project.find("file");
    if (it == project.end() || !it->is_string() || it->get_ref<const std::string&>().empty()) {
        throw std::runtime_error(std::string(kind) + " 类型 project.json 缺少字符串字段 file");
    }

    const std::filesystem::path authoredPath(it->get<std::string>());
    if (authoredPath.is_absolute()) {
        throw std::runtime_error(std::string(kind) + " 文件必须使用壁纸目录内的相对路径");
    }

    std::error_code ec;
    const std::filesystem::path candidate = std::filesystem::weakly_canonical(root / authoredPath, ec);
    if (ec || candidate.empty()) {
        throw std::runtime_error("无法解析 " + std::string(kind) + " 文件路径: " + authoredPath.string());
    }
    if (!isWithinRoot(root, candidate)) {
        throw std::runtime_error(std::string(kind) + " 文件路径越过了壁纸目录: " + authoredPath.string());
    }
    if (!std::filesystem::is_regular_file(candidate, ec) || ec) {
        throw std::runtime_error(std::string(kind) + " 文件不存在或不是普通文件: " + candidate.string());
    }
    return candidate;
}

} // namespace

ProjectDescriptor loadProjectDescriptor(const std::filesystem::path& inputPath) {
    std::error_code ec;
    const std::filesystem::path projectPath = std::filesystem::canonical(inputPath, ec);
    if (ec || !std::filesystem::is_regular_file(projectPath, ec) || ec) {
        throw std::runtime_error("project.json 不存在或不是普通文件: " + inputPath.string());
    }

    std::ifstream stream(projectPath);
    if (!stream) {
        throw std::runtime_error("无法读取 project.json: " + projectPath.string());
    }

    JSON project;
    try {
        stream >> project;
    } catch (const std::exception& e) {
        throw std::runtime_error("project.json 解析失败: " + std::string(e.what()));
    }
    if (!project.is_object()) {
        throw std::runtime_error("project.json 顶层必须是对象");
    }

    ProjectDescriptor descriptor;
    descriptor.projectJsonPath = projectPath;
    descriptor.rootDirectory = projectPath.parent_path();
    if (const auto title = project.find("title"); title != project.end() && title->is_string()) {
        descriptor.title = title->get<std::string>();
    } else {
        descriptor.title = descriptor.rootDirectory.filename().string();
    }

    const std::string type = normalizedType(project);
    if (type == "scene") {
        descriptor.kind = ProjectKind::Scene;
    } else if (type == "video") {
        descriptor.kind = ProjectKind::Video;
        descriptor.contentPath = resolveLocalContent(project, descriptor.rootDirectory, "video");
    } else if (type == "web") {
        descriptor.kind = ProjectKind::Web;
        descriptor.contentPath = resolveLocalContent(project, descriptor.rootDirectory, "web");
    } else {
        throw std::runtime_error("不支持的壁纸类型: " + type);
    }

    return descriptor;
}

const char* projectKindName(ProjectKind kind) {
    switch (kind) {
        case ProjectKind::Scene: return "scene";
        case ProjectKind::Video: return "video";
        case ProjectKind::Web: return "web";
    }
    return "unknown";
}

} // namespace MacApp::Wallpaper
