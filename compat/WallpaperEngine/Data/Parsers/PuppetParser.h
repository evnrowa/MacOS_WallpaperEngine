#pragma once

#include "WallpaperEngine/Data/Model/PuppetData.h"
#include "WallpaperEngine/Data/JSON.h"
#include <string>
#include <memory>

namespace WallpaperEngine::Data::Model {
class Project;
}

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace WallpaperEngine::Data::Parsers {

using JSON = WallpaperEngine::Data::JSON::JSON;

/**
 * Puppet 文件解析器
 * 支持简化的 JSON 格式
 */
class PuppetParser {
public:
    /**
     * 加载 puppet 文件
     * @param project 项目上下文
     * @param filename puppet 文件路径
     * @return Puppet 数据
     */
    static Model::PuppetDataUniquePtr load(const Model::Project& project, const std::string& filename);
    static Model::PuppetDataUniquePtr load(WallpaperEngine::Assets::AssetLocator& assets, const std::string& filename);
    
private:
    static Model::PuppetBone parseBone(const JSON& json);
    static Model::PuppetAttachment parseAttachment(const JSON& json);
    static Model::VertexWeight parseVertexWeight(const JSON& json);
    static Model::BoneAnimation parseAnimation(const JSON& json);
    static Model::BoneKeyframe parseKeyframe(const JSON& json);
};

} // namespace WallpaperEngine::Data::Parsers
