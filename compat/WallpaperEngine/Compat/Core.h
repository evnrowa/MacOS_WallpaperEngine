// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/asset_repository.hpp"
#include "scene_core/asset_store.hpp"
#include "scene_core/byte_reader.hpp"
#include "scene_core/diagnostics.hpp"
#include "scene_core/model.hpp"
#include "scene_core/package.hpp"
#include "scene_core/property.hpp"
#include "scene_core/texture.hpp"
#include "scene_core/user_setting.hpp"
#include "scene_core/value.hpp"

#include "WallpaperEngine/Data/Utils/FileView.h"

#include <glm/glm.hpp>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace WallpaperEngine::Logging {

class Log final {
  public:
    Log ();

    void addOutput (std::ostream* stream);
    void addError (std::ostream* stream);

    template <typename... Parts> void out (Parts... parts) {
        write (outputs_, parts...);
    }

    template <typename... Parts> void debug (Parts... parts) {
#if !defined(NDEBUG) && !ERRORONLY
        write (outputs_, parts...);
#else
        static_cast<void> (sizeof...(parts));
#endif
    }

    template <typename... Parts> void debugerror (Parts... parts) {
#if !defined(NDEBUG) && ERRORONLY
        write (errors_, parts...);
#else
        static_cast<void> (sizeof...(parts));
#endif
    }

    template <typename... Parts> void error (Parts... parts) {
        write (errors_, parts...);
    }

    template <class Exception = std::runtime_error, typename... Parts> [[noreturn]] void exception (Parts... parts) {
        std::ostringstream message;
        (message << ... << parts);
        write_text (errors_, message.str ());
        throw Exception (message.str ());
    }

    static Log& get ();

  private:
    template <typename... Parts> void write (const std::vector<std::ostream*>& destinations, Parts... parts) {
        std::ostringstream message;
        (message << ... << parts);
        write_text (destinations, message.str ());
    }

    void write_text (const std::vector<std::ostream*>& destinations, const std::string& message);

    std::mutex mutex_;
    std::vector<std::ostream*> outputs_;
    std::vector<std::ostream*> errors_;
};

} // namespace WallpaperEngine::Logging

#define sLog (WallpaperEngine::Logging::Log::get ())

namespace WallpaperEngine::Data::Utils {

using ReadStream = std::istream;
using ReadStreamSharedPtr = std::shared_ptr<ReadStream>;

class BinaryReader final {
  public:
    explicit BinaryReader (ReadStreamSharedPtr input);

    [[nodiscard]] std::uint32_t nextUInt32 () const;
    [[nodiscard]] int nextInt () const;
    [[nodiscard]] float nextFloat () const;
    [[nodiscard]] std::string nextNullTerminatedString () const;
    [[nodiscard]] std::string nextSizedString () const;
    void next (char* output, std::size_t count) const;
    [[nodiscard]] char next () const;
    [[nodiscard]] std::istream& base () const;
    [[nodiscard]] std::vector<std::byte> remainingBytes () const;

  private:
    ReadStreamSharedPtr input_;
};

using BinaryReaderUniquePtr = std::unique_ptr<BinaryReader>;

} // namespace WallpaperEngine::Data::Utils

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace WallpaperEngine::Data::Model {

class DynamicValue;
class Property;
struct UserSetting;

using PropertySharedPtr = std::shared_ptr<Property>;
using Properties = std::map<std::string, PropertySharedPtr>;
using DynamicValueUniquePtr = std::unique_ptr<DynamicValue>;
using UserSettingUniquePtr = std::unique_ptr<UserSetting>;
using ShaderConstantMap = std::map<std::string, UserSettingUniquePtr>;
using ComboMap = std::map<std::string, int>;
using TextureMap = std::map<int, std::string>;

} // namespace WallpaperEngine::Data::Model

namespace WallpaperEngine::Data::JSON {

class JsonExtensions;
using JsonSigned = std::int64_t;
using JsonUnsigned = std::uint64_t;
using JsonBinary = std::vector<std::uint8_t>;
using JSON = nlohmann::basic_json<std::map, std::vector, std::string, bool, JsonSigned, JsonUnsigned, double,
                                  std::allocator, nlohmann::adl_serializer, JsonBinary, JsonExtensions>;

template <typename Type> struct GlmVectorTraits {
    static constexpr bool supported = false;
};

template <glm::length_t Size, typename Scalar, glm::qualifier Precision>
struct GlmVectorTraits<glm::vec<Size, Scalar, Precision>> {
    static constexpr bool supported = true;
    static constexpr glm::length_t size = Size;
    using scalar = Scalar;
};

class JsonExtensions {
  public:
    using base_type = JSON;

    template <typename Type, std::enable_if_t<GlmVectorTraits<Type>::supported, int> = 0>
    [[nodiscard]] Type get () const {
        const std::string text = json ().template get<std::string> ();
        const auto components =
            scene_core::parse_numeric_components (text, static_cast<std::size_t> (GlmVectorTraits<Type>::size),
                                                  static_cast<std::size_t> (GlmVectorTraits<Type>::size));
        if (!components) {
            throw std::runtime_error ("invalid vector value: " + text);
        }
        Type result (0);
        for (glm::length_t index = 0; index < GlmVectorTraits<Type>::size; ++index) {
            result [index] =
                static_cast<typename GlmVectorTraits<Type>::scalar> (components->at (static_cast<std::size_t> (index)));
        }
        return result;
    }

    [[nodiscard]] base_type require (const std::string& key, const std::string& message) const;

    template <typename Type> [[nodiscard]] Type require (const std::string& key, const std::string& message) const {
        const auto iterator = json ().find (key);
        if (iterator == json ().end ()) {
            throw std::runtime_error (message + ". Contents: " + json ().dump ());
        }
        return iterator->template get<Type> ();
    }

    [[nodiscard]] std::optional<base_type> optional (const std::string& key) const;

    template <typename Type> [[nodiscard]] std::optional<Type> optional (const std::string& key) const {
        const auto iterator = json ().find (key);
        if (iterator == json ().end () || iterator->is_null ()) {
            return std::nullopt;
        }
        return iterator->template get<Type> ();
    }

    template <typename Type> [[nodiscard]] Type optional (const std::string& key, Type fallback) const {
        const auto iterator = json ().find (key);
        if (iterator == json ().end () || iterator->is_null ()) {
            return fallback;
        }
        return iterator->template get<Type> ();
    }

    [[nodiscard]] Model::UserSettingUniquePtr user (const std::string& key, const Model::Properties& properties) const;

    template <typename Type>
    [[nodiscard]] Model::UserSettingUniquePtr user (const std::string& key, const Model::Properties& properties,
                                                    Type fallback) const;

    template <typename Type, std::enable_if_t<GlmVectorTraits<Type>::supported, int> = 0> operator Type () const {
        return get<Type> ();
    }

  private:
    [[nodiscard]] const base_type& json () const {
        return *static_cast<const base_type*> (this);
    }
};

} // namespace WallpaperEngine::Data::JSON

namespace WallpaperEngine::Data::Model {

struct ConditionInfo final {
    std::string name;
    std::string condition;
};

class DynamicValue {
  public:
    using Listener = std::function<void (const DynamicValue&)>;
    using Disconnect = std::function<void ()>;

    enum UnderlyingType {
        Null = 0,
        IVec4 = 1,
        IVec3 = 2,
        IVec2 = 3,
        Vec4 = 4,
        Vec3 = 5,
        Vec2 = 6,
        Float = 7,
        Int = 8,
        Boolean = 9,
        String = 10,
    };

    DynamicValue ();
    explicit DynamicValue (const glm::ivec4& value);
    explicit DynamicValue (const glm::ivec3& value);
    explicit DynamicValue (const glm::ivec2& value);
    explicit DynamicValue (const glm::vec4& value);
    explicit DynamicValue (const glm::vec3& value);
    explicit DynamicValue (const glm::vec2& value);
    explicit DynamicValue (float value);
    explicit DynamicValue (int value);
    explicit DynamicValue (bool value);
    explicit DynamicValue (std::string value);
    virtual ~DynamicValue ();

    [[nodiscard]] const glm::ivec4& getIVec4 () const noexcept;
    [[nodiscard]] const glm::ivec3& getIVec3 () const noexcept;
    [[nodiscard]] const glm::ivec2& getIVec2 () const noexcept;
    [[nodiscard]] const glm::vec4& getVec4 () const noexcept;
    [[nodiscard]] const glm::vec3& getVec3 () const noexcept;
    [[nodiscard]] const glm::vec2& getVec2 () const noexcept;
    [[nodiscard]] const float& getFloat () const noexcept;
    [[nodiscard]] const int& getInt () const noexcept;
    [[nodiscard]] const bool& getBool () const noexcept;
    [[nodiscard]] const std::string& getString () const noexcept;
    [[nodiscard]] UnderlyingType getType () const noexcept;
    [[nodiscard]] virtual std::string toString () const;

    virtual void update (float value);
    virtual void update (int value);
    virtual void update (bool value);
    virtual void update (const glm::vec2& value);
    virtual void update (const glm::vec3& value);
    virtual void update (const glm::vec4& value);
    virtual void update (const glm::ivec2& value);
    virtual void update (const glm::ivec3& value);
    virtual void update (const glm::ivec4& value);
    virtual void update (const std::string& value);
    virtual void update (const DynamicValue& other);
    virtual void update ();

    Disconnect listen (const Listener& callback);
    void connect (DynamicValue* other);
    void disconnect ();
    void attachCondition (const ConditionInfo& condition);

    [[nodiscard]] scene_core::Value coreValue () const;
    void updateCoreValue (const scene_core::Value& value);

  private:
    void publish (scene_core::Value value);
    void set_numeric_mirrors (float value);

    std::shared_ptr<bool> alive_ = std::make_shared<bool> (true);
    std::vector<std::function<void ()>> connections_;
    std::optional<ConditionInfo> condition_;
    scene_core::ObservableValue observable_;

    glm::ivec4 ivec4_ {0};
    glm::ivec3 ivec3_ {0};
    glm::ivec2 ivec2_ {0};
    glm::vec4 vec4_ {0.0F};
    glm::vec3 vec3_ {0.0F};
    glm::vec2 vec2_ {0.0F};
    float float_ = 0.0F;
    int int_ = 0;
    bool bool_ = false;
    std::string string_;
    UnderlyingType type_ = Null;
};

struct PropertyData {
    std::string name;
    std::string text;
};

struct SliderData final {
    float min = 0.0F;
    float max = 0.0F;
    float step = 0.0F;
};

struct ComboData final {
    std::map<std::string, std::string> values;
};

class Property : public DynamicValue, public PropertyData {
  public:
    explicit Property (PropertyData data);
    using DynamicValue::update;
    virtual void update (const std::string& value) = 0;
    [[nodiscard]] virtual std::string dump () const;
};

class PropertySlider final : public Property {
  public:
    PropertySlider (PropertyData data, SliderData slider, float value);
    using Property::update;
    void update (const std::string& value) override;
    SliderData slider;
};

class PropertyBoolean final : public Property {
  public:
    PropertyBoolean (PropertyData data, bool value);
    using Property::update;
    void update (const std::string& value) override;
};

class PropertyColor final : public Property {
  public:
    PropertyColor (PropertyData data, const glm::vec3& value);
    using Property::update;
    void update (const std::string& value) override;
};

class PropertyCombo final : public Property {
  public:
    PropertyCombo (PropertyData data, ComboData combo, std::string value);
    using Property::update;
    void update (const std::string& value) override;
    ComboData combo;
};

class PropertyText final : public Property {
  public:
    explicit PropertyText (PropertyData data);
    using Property::update;
    void update (const std::string& value) override;
    [[nodiscard]] std::string toString () const override;
};

class PropertySceneTexture final : public Property {
  public:
    PropertySceneTexture (PropertyData data, std::string value);
    using Property::update;
    void update (const std::string& value) override;
    [[nodiscard]] const std::string& value () const noexcept;
};

class PropertyFile final : public Property {
  public:
    PropertyFile (PropertyData data, std::string value);
    using Property::update;
    void update (const std::string& value) override;
    [[nodiscard]] const std::string& value () const noexcept;
};

class PropertyTextInput final : public Property {
  public:
    PropertyTextInput (PropertyData data, std::string value);
    using Property::update;
    void update (const std::string& value) override;
};

struct UserSetting final {
    DynamicValueUniquePtr value;
    PropertySharedPtr property;
    std::optional<ConditionInfo> condition;
};

enum BlendingMode {
    BlendingMode_Unknown = 0,
    BlendingMode_Normal = 1,
    BlendingMode_Translucent = 2,
    BlendingMode_Additive = 3,
};

enum CullingMode {
    CullingMode_Unknown = 0,
    CullingMode_Normal = 1,
    CullingMode_Disable = 2,
};

enum DepthtestMode {
    DepthtestMode_Unknown = 0,
    DepthtestMode_Disabled = 1,
    DepthtestMode_Enabled = 2,
};

enum DepthwriteMode {
    DepthwriteMode_Unknown = 0,
    DepthwriteMode_Disabled = 1,
    DepthwriteMode_Enabled = 2,
};

struct MaterialPass final {
    BlendingMode blending = BlendingMode_Unknown;
    CullingMode cullmode = CullingMode_Unknown;
    DepthtestMode depthtest = DepthtestMode_Unknown;
    DepthwriteMode depthwrite = DepthwriteMode_Unknown;
    std::string shader;
    TextureMap textures;
    TextureMap usertextures;
    ComboMap combos;
    ShaderConstantMap constants;
};

using MaterialPassUniquePtr = std::unique_ptr<MaterialPass>;

struct Material final {
    std::string filename;
    std::vector<MaterialPassUniquePtr> passes;
};

using MaterialUniquePtr = std::unique_ptr<Material>;

struct Project final {
    enum Type {
        Type_Scene = 0,
        Type_Web = 1,
        Type_Video = 2,
        Type_Unknown = 3,
    };

    Project ();
    ~Project ();
    Project (Project&&) noexcept;
    Project& operator= (Project&&) noexcept;

    std::string title;
    Type type = Type_Unknown;
    std::string workshopId;
    bool supportsAudioProcessing = false;
    Properties properties;
    std::unique_ptr<int> wallpaper;
    std::unique_ptr<WallpaperEngine::Assets::AssetLocator> assetLocator;
};

using ProjectUniquePtr = std::unique_ptr<Project>;

} // namespace WallpaperEngine::Data::Model

namespace WallpaperEngine::Data::Builders {

class UserSettingBuilder final {
  public:
    template <typename Type> static Model::UserSettingUniquePtr fromValue (Type value) {
        auto dynamic = std::make_unique<Model::DynamicValue> ();
        if constexpr (std::is_same_v<std::decay_t<Type>, double>) {
            dynamic->update (static_cast<float> (value));
        } else if constexpr (std::is_same_v<std::decay_t<Type>, std::string>) {
            dynamic->update (value);
        } else {
            dynamic->update (value);
        }
        auto setting = std::make_unique<Model::UserSetting> ();
        setting->value = std::move (dynamic);
        return setting;
    }
};

class VectorBuilder final {
  public:
    static int preparseSize (const std::string& value);

    template <typename Type> [[nodiscard]] static Type parse (const std::string& value) {
        static_assert (JSON::GlmVectorTraits<Type>::supported, "VectorBuilder requires a GLM vector type");
        constexpr std::size_t count = static_cast<std::size_t> (JSON::GlmVectorTraits<Type>::size);
        const auto components = scene_core::parse_numeric_components (value, count, count);
        if (!components) {
            throw std::runtime_error ("invalid vector value: " + value);
        }
        Type result (0);
        for (std::size_t index = 0; index < count; ++index) {
            result [static_cast<glm::length_t> (index)] =
                static_cast<typename JSON::GlmVectorTraits<Type>::scalar> (components->at (index));
        }
        return result;
    }
};

} // namespace WallpaperEngine::Data::Builders

namespace WallpaperEngine::Data::Assets {

enum ContainerVersion {
    ContainerVersion_UNKNOWN = 0,
    ContainerVersion_TEXB0001 = 1,
    ContainerVersion_TEXB0002 = 2,
    ContainerVersion_TEXB0003 = 3,
    ContainerVersion_TEXB0004 = 4,
};

enum AnimatedVersion {
    AnimatedVersion_UNKNOWN = 0,
    AnimatedVersion_TEXS0002 = 2,
    AnimatedVersion_TEXS0003 = 3,
};

enum FIF {
    FIF_UNKNOWN = -1,
    FIF_BMP = 0,
    FIF_ICO = 1,
    FIF_JPEG = 2,
    FIF_JNG = 3,
    FIF_KOALA = 4,
    FIF_LBM = 5,
    FIF_IFF = FIF_LBM,
    FIF_MNG = 6,
    FIF_PBM = 7,
    FIF_PBMRAW = 8,
    FIF_PCD = 9,
    FIF_PCX = 10,
    FIF_PGM = 11,
    FIF_PGMRAW = 12,
    FIF_PNG = 13,
    FIF_PPM = 14,
    FIF_PPMRAW = 15,
    FIF_RAS = 16,
    FIF_TARGA = 17,
    FIF_TIFF = 18,
    FIF_WBMP = 19,
    FIF_PSD = 20,
    FIF_CUT = 21,
    FIF_XBM = 22,
    FIF_XPM = 23,
    FIF_DDS = 24,
    FIF_GIF = 25,
    FIF_HDR = 26,
    FIF_FAXG3 = 27,
    FIF_SGI = 28,
    FIF_EXR = 29,
    FIF_J2K = 30,
    FIF_JP2 = 31,
    FIF_PFM = 32,
    FIF_PICT = 33,
    FIF_RAW = 34,
    FIF_WEBP = 35,
    FIF_MP4 = FIF_WEBP,
    FIF_JXR = 36,
};

enum TextureFormat : std::uint32_t {
    TextureFormat_ARGB8888 = 0,
    TextureFormat_RGB888 = 1,
    TextureFormat_RGB565 = 2,
    TextureFormat_DXT5 = 4,
    TextureFormat_DXT3 = 6,
    TextureFormat_DXT1 = 7,
    TextureFormat_RG88 = 8,
    TextureFormat_R8 = 9,
    TextureFormat_RG1616f = 10,
    TextureFormat_R16f = 11,
    TextureFormat_BC7 = 12,
    TextureFormat_RGBa1010102 = 13,
    TextureFormat_RGBA16161616f = 14,
    TextureFormat_RGB161616f = 15,
    TextureFormat_UNKNOWN = 0xFFFFFFFFU,
};

enum TextureFlags : std::uint32_t {
    TextureFlags_NoFlags = 0,
    TextureFlags_NoInterpolation = 1,
    TextureFlags_ClampUVs = 2,
    TextureFlags_IsGif = 4,
    TextureFlags_ClampUVsBorder = 8,
    TextureFlags_AlphaChannelPriority = 524288,
    TextureFlags_FormatCombo = 8388608,
};

struct Mipmap final {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t compression = 0;
    int uncompressedSize = 0;
    int compressedSize = 0;
    std::unique_ptr<char []> compressedData;
    std::unique_ptr<char []> uncompressedData;
    std::string json;
};

using MipmapSharedPtr = std::shared_ptr<Mipmap>;
using MipmapList = std::vector<MipmapSharedPtr>;

struct Frame final {
    std::uint32_t frameNumber = 0;
    float frametime = 0.0F;
    float x = 0.0F;
    float y = 0.0F;
    float width1 = 0.0F;
    float width2 = 0.0F;
    float height1 = 0.0F;
    float height2 = 0.0F;
};

using FrameSharedPtr = std::shared_ptr<Frame>;

struct Texture final {
    ContainerVersion containerVersion = ContainerVersion_UNKNOWN;
    AnimatedVersion animatedVersion = AnimatedVersion_UNKNOWN;
    std::uint32_t flags = TextureFlags_NoFlags;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t textureWidth = 0;
    std::uint32_t textureHeight = 0;
    std::uint32_t gifWidth = 0;
    std::uint32_t gifHeight = 0;
    TextureFormat format = TextureFormat_UNKNOWN;
    FIF freeImageFormat = FIF_UNKNOWN;
    bool isVideoMp4 = false;
    std::uint32_t imageCount = 0;
    std::map<std::uint32_t, MipmapList> images;
    std::vector<FrameSharedPtr> frames;
    std::uint32_t spritesheetCols = 0;
    std::uint32_t spritesheetRows = 0;
    std::uint32_t spritesheetFrames = 0;
    float spritesheetDuration = 0.0F;
    std::vector<std::uint32_t> spritesheetSequenceCells;
    std::vector<float> spritesheetFrameDurations;

    [[nodiscard]] bool isAnimated () const noexcept {
        return (flags & TextureFlags_IsGif) != 0;
    }

    [[nodiscard]] bool hasSpritesheet () const noexcept {
        return spritesheetFrames != 0;
    }
};

using TextureUniquePtr = std::unique_ptr<Texture>;

} // namespace WallpaperEngine::Data::Assets

namespace WallpaperEngine::FileSystem::Adapters {

class Adapter {
  public:
    explicit Adapter (std::shared_ptr<scene_core::AssetStore> store);
    virtual ~Adapter () = default;

    [[nodiscard]] Data::Utils::ReadStreamSharedPtr open (const std::filesystem::path& path) const;
    [[nodiscard]] bool exists (const std::filesystem::path& path) const noexcept;
    [[nodiscard]] std::filesystem::path physicalPath (const std::filesystem::path& path) const;
    [[nodiscard]] const std::shared_ptr<scene_core::AssetStore>& store () const noexcept;

  protected:
    std::shared_ptr<scene_core::AssetStore> store_;
};

using AdapterSharedPtr = std::shared_ptr<Adapter>;

class VirtualAdapter final : public Adapter {
  public:
    using Text = std::string;

    VirtualAdapter ();
    void add (const std::filesystem::path& path, const char* data);
    void add (const std::filesystem::path& path, const Data::JSON::JSON& data);
    void add (const std::filesystem::path& path, const Text& data);

  private:
    std::shared_ptr<scene_core::MemoryStore> memory_;
};

} // namespace WallpaperEngine::FileSystem::Adapters

namespace WallpaperEngine::FileSystem {

class Container final {
  public:
    Container ();

    [[nodiscard]] Data::Utils::ReadStreamSharedPtr read (const std::filesystem::path& path) const;
    [[nodiscard]] std::string readString (const std::filesystem::path& path) const;
    [[nodiscard]] std::optional<Data::Utils::ReadOnlyFileView> readFileView (const std::filesystem::path& path) const;
    [[nodiscard]] std::filesystem::path physicalPath (const std::filesystem::path& path) const;
    Adapters::AdapterSharedPtr mount (const std::filesystem::path& path, const std::filesystem::path& mountPoint);
    [[nodiscard]] Adapters::VirtualAdapter& getVFS () const;
    [[nodiscard]] std::shared_ptr<scene_core::OverlayStore> store () const noexcept;

  private:
    std::shared_ptr<scene_core::OverlayStore> overlay_;
    std::shared_ptr<Adapters::VirtualAdapter> virtual_;
    std::vector<Adapters::AdapterSharedPtr> mounts_;
};

using ContainerUniquePtr = std::unique_ptr<Container>;

} // namespace WallpaperEngine::FileSystem

namespace WallpaperEngine::Assets {

using namespace WallpaperEngine::Data::Model;
using namespace WallpaperEngine::FileSystem;

class AssetLocator final {
  public:
    explicit AssetLocator (ContainerUniquePtr filesystem);

    [[nodiscard]] std::string vertexShader (const std::filesystem::path& filename) const;
    [[nodiscard]] std::string fragmentShader (const std::filesystem::path& filename) const;
    [[nodiscard]] std::string includeShader (const std::filesystem::path& filename) const;
    [[nodiscard]] Data::Utils::ReadStreamSharedPtr texture (const std::filesystem::path& filename) const;
    [[nodiscard]] std::string readString (const std::filesystem::path& filename) const;
    [[nodiscard]] Data::Utils::ReadStreamSharedPtr read (const std::filesystem::path& path) const;
    [[nodiscard]] std::optional<Data::Utils::ReadOnlyFileView> readFileView (const std::filesystem::path& path) const;
    [[nodiscard]] std::filesystem::path physicalPath (const std::filesystem::path& path) const;

    // Product-owned, highest-priority derived assets. Replacement is atomic;
    // clear restores the immutable mounted source without remounting or
    // modifying user files.
    void replaceDerivedTextAssets (
        const std::vector<std::pair<std::filesystem::path, std::string>>& files);
    void clearDerivedAssets () noexcept;
    [[nodiscard]] std::size_t derivedAssetCount () const noexcept;

  private:
    ContainerUniquePtr filesystem_;
    scene_core::AssetRepository repository_;
    std::shared_ptr<scene_core::MemoryStore> derivedOverlay_;
};

using AssetLocatorUniquePtr = std::unique_ptr<AssetLocator>;

} // namespace WallpaperEngine::Assets

namespace WallpaperEngine::Data::Parsers {

using JSON = WallpaperEngine::Data::JSON::JSON;

class PropertyParser final {
  public:
    [[nodiscard]] static Model::PropertySharedPtr parse (const JSON& data, const std::string& name);
};

class UserSettingParser final {
  public:
    [[nodiscard]] static Model::UserSettingUniquePtr parse (const JSON& data, const Model::Properties& properties);
};

enum class TextureMipmapRetention {
    All,
    LargestPerImage,
};

struct TextureParseOptions final {
    TextureMipmapRetention mipmapRetention = TextureMipmapRetention::All;
    bool retainCompressedData = true;
};

class TextureParser final {
  public:
    using MetadataLoader = std::function<std::string (const std::string&)>;

    [[nodiscard]] static Assets::TextureUniquePtr parse (const Utils::BinaryReader& reader);
    [[nodiscard]] static Assets::TextureUniquePtr parse (const Utils::BinaryReader& reader,
                                                         const TextureParseOptions& options);
    [[nodiscard]] static Assets::TextureUniquePtr parse (const Utils::BinaryReader& reader, const std::string& filename,
                                                         MetadataLoader metadataLoader);
};

} // namespace WallpaperEngine::Data::Parsers

namespace WallpaperEngine::Data::JSON {

template <typename Type>
Model::UserSettingUniquePtr JsonExtensions::user (const std::string& key, const Model::Properties& properties,
                                                  Type fallback) const {
    const auto item = optional (key);
    if (!item) {
        return Builders::UserSettingBuilder::fromValue (std::move (fallback));
    }
    return Parsers::UserSettingParser::parse (*item, properties);
}

} // namespace WallpaperEngine::Data::JSON
