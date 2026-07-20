#include "MacApp/Wallpaper/SceneWallpaperLoader.h"

#include "MacApp/Wallpaper/WallpaperProjectDescriptor.h"
#include "SceneRuntime/EffectOptimization/EffectOptimizedSceneLoader.h"
#include "SceneRuntime/SceneLoader.h"
#include "WallpaperEngine/FileSystem/Container.h"
#include "WallpaperEngine/Logging/Log.h"

namespace MacApp::Wallpaper {
namespace {

static NSString* const kSceneAppErrorDomain = @"SceneAppController";

bool isDirectoryPath(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && std::filesystem::is_directory(path, ec);
}

std::optional<std::filesystem::path> findAssetsDir(const std::filesystem::path& start) {
    std::filesystem::path path = start;
    for (int i = 0; i < 8; i++) {
        const auto candidate = path / "assets";
        if (isDirectoryPath(candidate)) return candidate;
        if (!path.has_parent_path()) break;
        path = path.parent_path();
    }
    return std::nullopt;
}

} // namespace

std::optional<std::filesystem::path> resolveAssetsDirectory(
    const std::filesystem::path& launchCwd,
    const std::optional<std::filesystem::path>& configuredAssetsDir,
    NSError** error
) {
    if (configuredAssetsDir.has_value()) {
        if (isDirectoryPath(*configuredAssetsDir)) {
            return *configuredAssetsDir;
        }
        if (error) {
            NSString* message = [NSString
                stringWithFormat:@"配置的全局 assets 目录不存在: %s",
                                 configuredAssetsDir->string().c_str()];
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:4
                                     userInfo:@{NSLocalizedDescriptionKey: message}];
        }
        return std::nullopt;
    }

    const auto fixedAssetsDir = launchCwd / "assets";
    if (isDirectoryPath(fixedAssetsDir)) {
        return fixedAssetsDir;
    }

    auto assetsDir = findAssetsDir(launchCwd);
    if (assetsDir.has_value()) {
        sLog.out(
            "[WARN] ./assets not found at launchCwd; using fallback assets dir: ",
            assetsDir->string()
        );
    }
    return assetsDir;
}

bool buildWallpaperForURL(
    NSURL* url,
    const std::filesystem::path& launchCwd,
    const std::optional<std::filesystem::path>& configuredAssetsDir,
    WallpaperLoadResult& out,
    NSError** error
) {
    if (!url) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"无效的壁纸路径"}];
        }
        return false;
    }

    const char* fsRep = url.fileSystemRepresentation;
    if (!fsRep || !fsRep[0]) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:2
                                     userInfo:@{NSLocalizedDescriptionKey: @"无法解析壁纸路径"}];
        }
        return false;
    }

    std::filesystem::path projectJsonPath = std::filesystem::absolute(fsRep);
    if (!std::filesystem::exists(projectJsonPath)) {
        if (error) {
            NSString* message = [NSString
                stringWithFormat:@"project.json 不存在: %s",
                                 projectJsonPath.string().c_str()];
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:3
                                     userInfo:@{NSLocalizedDescriptionKey: message}];
        }
        return false;
    }

    ProjectDescriptor descriptor;
    try {
        descriptor = loadProjectDescriptor(projectJsonPath);
    } catch (const std::exception& errorDescription) {
        if (error) {
            *error = [NSError
                errorWithDomain:kSceneAppErrorDomain
                           code:5
                       userInfo:@{
                           NSLocalizedDescriptionKey:
                               [NSString stringWithUTF8String:errorDescription.what()]
                       }];
        }
        return false;
    }

    projectJsonPath = descriptor.projectJsonPath;
    if (descriptor.kind == ProjectKind::Video) {
        out.kind = WallpaperLoadKind::Video;
        out.projectJsonPath = std::move(projectJsonPath);
        out.videoPath = std::move(descriptor.contentPath);
        return true;
    }
    if (descriptor.kind == ProjectKind::Web) {
        out.kind = WallpaperLoadKind::Web;
        out.projectJsonPath = std::move(projectJsonPath);
        out.webPath = std::move(descriptor.contentPath);
        return true;
    }
    if (descriptor.kind != ProjectKind::Scene) {
        if (error) {
            NSString* message = [NSString
                stringWithFormat:@"macOS 前端暂不支持 %s 类型壁纸",
                                 projectKindName(descriptor.kind)];
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:8
                                     userInfo:@{NSLocalizedDescriptionKey: message}];
        }
        return false;
    }

    const std::filesystem::path rootDir = descriptor.rootDirectory;
    const std::filesystem::path extractedOutputDir = rootDir / "output";
    auto container = std::make_unique<WallpaperEngine::FileSystem::Container>();

    if (std::filesystem::exists(extractedOutputDir) &&
        std::filesystem::is_directory(extractedOutputDir)) {
        try {
            container->mount(extractedOutputDir, "/");
        } catch (...) {
            sLog.error(
                "[ERROR] failed to mount extracted output at / : ",
                extractedOutputDir.string()
            );
        }
    }

    try {
        container->mount(rootDir, "/");
    } catch (...) {
        sLog.error("[ERROR] failed to mount scene rootDir at / : ", rootDir.string());
    }

    const auto scenePackage = rootDir / "scene.pkg";
    if (std::filesystem::exists(scenePackage)) {
        try {
            container->mount(scenePackage, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount scene.pkg at / : ", scenePackage.string());
        }
    }

    const auto gifScenePackage = rootDir / "gifscene.pkg";
    if (std::filesystem::exists(gifScenePackage)) {
        try {
            container->mount(gifScenePackage, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount gifscene.pkg at / : ", gifScenePackage.string());
        }
    }

    const auto assetsDir = resolveAssetsDirectory(launchCwd, configuredAssetsDir, error);
    if (assetsDir.has_value()) {
        try {
            container->mount(*assetsDir, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount global assets at / : ", assetsDir->string());
        }
    } else {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:4
                                     userInfo:@{NSLocalizedDescriptionKey: @"未找到全局 assets 目录"}];
        }
        return false;
    }

    auto assets = std::make_unique<WallpaperEngine::Assets::AssetLocator>(
        std::move(container)
    );

    SceneRuntime::SceneRuntime scene;
    try {
        id<MTLDevice> optimizerDevice = MTLCreateSystemDefaultDevice();
        scene = SceneRuntime::EffectOptimization::loadSceneWithEffectOptimization(
            projectJsonPath.filename().string(), *assets, optimizerDevice);
    } catch (const std::exception& errorDescription) {
        if (error) {
            *error = [NSError
                errorWithDomain:kSceneAppErrorDomain
                           code:5
                       userInfo:@{
                           NSLocalizedDescriptionKey:
                               [NSString stringWithUTF8String:errorDescription.what()]
                       }];
        }
        return false;
    }

    out.assets = std::move(assets);
    out.scene = std::move(scene);
    out.projectJsonPath = std::move(projectJsonPath);
    out.kind = WallpaperLoadKind::Scene;
    return true;
}

} // namespace MacApp::Wallpaper
