// SPDX-License-Identifier: Apache-2.0
#include "WallpaperEngine/Compat/Core.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>

namespace {

using CompatJson = WallpaperEngine::Data::JSON::JSON;

[[nodiscard]] scene_core::Json core_json (const CompatJson& value) {
    return scene_core::Json::parse (value.dump ());
}

[[nodiscard]] WallpaperEngine::Data::Utils::ReadStreamSharedPtr stream_from_asset (const scene_core::ByteAsset& asset) {
    return std::make_shared<std::istringstream> (asset.text (), std::ios::binary);
}

[[nodiscard]] std::string mount_name (const std::filesystem::path& path) {
    std::string value = path.generic_string ();
    while (!value.empty () && value.front () == '/') {
        value.erase (value.begin ());
    }
    while (!value.empty () && value.back () == '/') {
        value.pop_back ();
    }
    return value;
}

template <typename Destination, typename Source> void copy_bytes (Destination& destination, const Source& source) {
    if (source.empty ()) {
        destination.reset ();
        return;
    }
    destination = std::make_unique<char []> (source.size ());
    std::memcpy (destination.get (), source.data (), source.size ());
}

[[nodiscard]] int checked_int_size (std::size_t size, std::string_view context) {
    if (size > static_cast<std::size_t> (std::numeric_limits<int>::max ())) {
        throw std::runtime_error (std::string (context) + " exceeds the compatibility size range");
    }
    return static_cast<int> (size);
}

[[nodiscard]] WallpaperEngine::Data::Assets::TextureUniquePtr compatible_texture (
    const scene_core::TextureAsset& source) {
    namespace Compat = WallpaperEngine::Data::Assets;

    auto result = std::make_unique<Compat::Texture> ();
    result->containerVersion = static_cast<Compat::ContainerVersion> (source.declared_container);
    result->animatedVersion = static_cast<Compat::AnimatedVersion> (source.animation);
    result->flags = source.flags;
    result->width = source.width;
    result->height = source.height;
    result->textureWidth = source.storage_width;
    result->textureHeight = source.storage_height;
    result->gifWidth = source.animation_width;
    result->gifHeight = source.animation_height;
    result->format = static_cast<Compat::TextureFormat> (source.format);
    result->freeImageFormat =
        source.source_image_format ? static_cast<Compat::FIF> (*source.source_image_format) : Compat::FIF_UNKNOWN;
    result->isVideoMp4 = source.is_mp4;
    result->imageCount = static_cast<std::uint32_t> (source.images.size ());
    result->spritesheetCols = source.spritesheet_columns;
    result->spritesheetRows = source.spritesheet_rows;
    result->spritesheetFrames = source.spritesheet_frame_count;
    result->spritesheetDuration = source.spritesheet_duration;
    result->spritesheetSequenceCells = source.spritesheet_cells;
    result->spritesheetFrameDurations = source.spritesheet_frame_durations;

    for (const auto& [image_index, source_mips] : source.images) {
        auto& destination_mips = result->images [image_index];
        destination_mips.reserve (source_mips.size ());
        for (const auto& source_mip : source_mips) {
            auto mip = std::make_shared<Compat::Mipmap> ();
            mip->width = source_mip.width;
            mip->height = source_mip.height;
            mip->compression = source_mip.compression;
            mip->uncompressedSize = checked_int_size (source_mip.decoded_bytes.size (), "decoded texture mip");
            mip->compressedSize = checked_int_size (source_mip.compressed_bytes.size (), "compressed texture mip");
            copy_bytes (mip->uncompressedData, source_mip.decoded_bytes);
            copy_bytes (mip->compressedData, source_mip.compressed_bytes);
            mip->json = source_mip.metadata_json;
            destination_mips.push_back (std::move (mip));
        }
    }

    result->frames.reserve (source.frames.size ());
    for (const auto& source_frame : source.frames) {
        auto frame = std::make_shared<Compat::Frame> ();
        frame->frameNumber = source_frame.image_index;
        frame->frametime = source_frame.duration;
        frame->x = source_frame.x;
        frame->y = source_frame.y;
        frame->width1 = source_frame.width_a;
        frame->width2 = source_frame.width_b;
        frame->height1 = source_frame.height_a;
        frame->height2 = source_frame.height_b;
        result->frames.push_back (std::move (frame));
    }
    return result;
}

[[nodiscard]] scene_core::PropertyPtr core_property_for (
    const WallpaperEngine::Data::Model::PropertySharedPtr& property) {
    using namespace WallpaperEngine::Data::Model;
    if (!property) {
        return nullptr;
    }

    const PropertyData data {property->name, property->text};
    if (const auto* slider = dynamic_cast<const PropertySlider*> (property.get ())) {
        return std::make_shared<scene_core::Property> (
            data.name, data.text, scene_core::PropertyKind::slider, property->coreValue (),
            scene_core::SliderSpec {slider->slider.min, slider->slider.max, slider->slider.step});
    }
    if (dynamic_cast<const PropertyBoolean*> (property.get ())) {
        return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::boolean,
                                                       property->coreValue ());
    }
    if (dynamic_cast<const PropertyColor*> (property.get ())) {
        return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::color,
                                                       property->coreValue ());
    }
    if (const auto* combo = dynamic_cast<const PropertyCombo*> (property.get ())) {
        scene_core::ComboSpec spec;
        spec.label_to_value = combo->combo.values;
        return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::combo,
                                                       property->coreValue (), std::nullopt, std::move (spec));
    }
    if (dynamic_cast<const PropertyText*> (property.get ())) {
        return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::text,
                                                       property->coreValue ());
    }
    if (dynamic_cast<const PropertySceneTexture*> (property.get ())) {
        return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::scene_texture,
                                                       property->coreValue ());
    }
    if (dynamic_cast<const PropertyFile*> (property.get ())) {
        return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::file,
                                                       property->coreValue ());
    }
    return std::make_shared<scene_core::Property> (data.name, data.text, scene_core::PropertyKind::text_input,
                                                   property->coreValue ());
}

[[nodiscard]] std::optional<std::string> setting_source_name (const CompatJson& data) {
    if (!data.is_object ()) {
        return std::nullopt;
    }
    const auto user = data.find ("user");
    if (user == data.end ()) {
        return std::nullopt;
    }
    if (user->is_string ()) {
        return user->template get<std::string> ();
    }
    if (user->is_object ()) {
        const auto name = user->find ("name");
        if (name != user->end () && name->is_string ()) {
            return name->template get<std::string> ();
        }
    }
    return std::nullopt;
}

} // namespace

namespace WallpaperEngine::Logging {

Log::Log () = default;

void Log::addOutput (std::ostream* stream) {
    if (!stream) {
        return;
    }
    std::lock_guard lock (mutex_);
    if (std::find (outputs_.begin (), outputs_.end (), stream) == outputs_.end ()) {
        outputs_.push_back (stream);
    }
}

void Log::addError (std::ostream* stream) {
    if (!stream) {
        return;
    }
    std::lock_guard lock (mutex_);
    if (std::find (errors_.begin (), errors_.end (), stream) == errors_.end ()) {
        errors_.push_back (stream);
    }
}

Log& Log::get () {
    static Log instance;
    return instance;
}

void Log::write_text (const std::vector<std::ostream*>& destinations, const std::string& message) {
    std::lock_guard lock (mutex_);
    for (std::ostream* destination : destinations) {
        if (destination) {
            *destination << message << std::endl;
        }
    }
}

} // namespace WallpaperEngine::Logging

namespace WallpaperEngine::Data::Utils {

BinaryReader::BinaryReader (ReadStreamSharedPtr input) : input_ (std::move (input)) {
    if (!input_) {
        throw std::invalid_argument ("BinaryReader requires an input stream");
    }
}

void BinaryReader::next (char* output, std::size_t count) const {
    if (count == 0) {
        return;
    }
    input_->read (output, static_cast<std::streamsize> (count));
    if (input_->gcount () != static_cast<std::streamsize> (count)) {
        throw std::runtime_error ("unexpected end of binary input");
    }
}

char BinaryReader::next () const {
    char value = 0;
    next (&value, 1);
    return value;
}

std::uint32_t BinaryReader::nextUInt32 () const {
    std::array<unsigned char, 4> bytes {};
    next (reinterpret_cast<char*> (bytes.data ()), bytes.size ());
    return static_cast<std::uint32_t> (bytes [0]) | (static_cast<std::uint32_t> (bytes [1]) << 8U) |
           (static_cast<std::uint32_t> (bytes [2]) << 16U) | (static_cast<std::uint32_t> (bytes [3]) << 24U);
}

int BinaryReader::nextInt () const {
    return static_cast<std::int32_t> (nextUInt32 ());
}

float BinaryReader::nextFloat () const {
    const std::uint32_t bits = nextUInt32 ();
    float value = 0.0F;
    std::memcpy (&value, &bits, sizeof (value));
    return value;
}

std::string BinaryReader::nextNullTerminatedString () const {
    std::string result;
    for (;;) {
        const char value = next ();
        if (value == '\0') {
            return result;
        }
        if (result.size () >= 16U * 1024U * 1024U) {
            throw std::runtime_error ("binary string exceeds configured limit");
        }
        result.push_back (value);
    }
}

std::string BinaryReader::nextSizedString () const {
    const std::uint32_t length = nextUInt32 ();
    std::string result (length, '\0');
    next (result.data (), result.size ());
    return result;
}

std::istream& BinaryReader::base () const {
    return *input_;
}

std::vector<std::byte> BinaryReader::remainingBytes () const {
    std::vector<char> raw ((std::istreambuf_iterator<char> (*input_)), std::istreambuf_iterator<char> ());
    std::vector<std::byte> result (raw.size ());
    if (!raw.empty ()) {
        std::memcpy (result.data (), raw.data (), raw.size ());
    }
    return result;
}

} // namespace WallpaperEngine::Data::Utils

namespace WallpaperEngine::Data::JSON {

JSON JsonExtensions::require (const std::string& key, const std::string& message) const {
    const auto& self = *static_cast<const JSON*> (this);
    const auto iterator = self.find (key);
    if (iterator == self.end ()) {
        throw std::runtime_error (message + ". Contents: " + self.dump ());
    }
    return *iterator;
}

std::optional<JSON> JsonExtensions::optional (const std::string& key) const {
    const auto& self = *static_cast<const JSON*> (this);
    const auto iterator = self.find (key);
    if (iterator == self.end () || iterator->is_null ()) {
        return std::nullopt;
    }
    return *iterator;
}

Model::UserSettingUniquePtr JsonExtensions::user (const std::string& key, const Model::Properties& properties) const {
    const auto item = optional (key);
    if (!item) {
        throw std::runtime_error ("missing user setting: " + key);
    }
    return Parsers::UserSettingParser::parse (*item, properties);
}

} // namespace WallpaperEngine::Data::JSON

namespace WallpaperEngine::Data::Model {

DynamicValue::DynamicValue () = default;

DynamicValue::DynamicValue (const glm::ivec4& value) {
    update (value);
}

DynamicValue::DynamicValue (const glm::ivec3& value) {
    update (value);
}

DynamicValue::DynamicValue (const glm::ivec2& value) {
    update (value);
}

DynamicValue::DynamicValue (const glm::vec4& value) {
    update (value);
}

DynamicValue::DynamicValue (const glm::vec3& value) {
    update (value);
}

DynamicValue::DynamicValue (const glm::vec2& value) {
    update (value);
}

DynamicValue::DynamicValue (float value) {
    update (value);
}

DynamicValue::DynamicValue (int value) {
    update (value);
}

DynamicValue::DynamicValue (bool value) {
    update (value);
}

DynamicValue::DynamicValue (std::string value) {
    update (value);
}

DynamicValue::~DynamicValue () {
    *alive_ = false;
    disconnect ();
}

const glm::ivec4& DynamicValue::getIVec4 () const noexcept {
    return ivec4_;
}

const glm::ivec3& DynamicValue::getIVec3 () const noexcept {
    return ivec3_;
}

const glm::ivec2& DynamicValue::getIVec2 () const noexcept {
    return ivec2_;
}

const glm::vec4& DynamicValue::getVec4 () const noexcept {
    return vec4_;
}

const glm::vec3& DynamicValue::getVec3 () const noexcept {
    return vec3_;
}

const glm::vec2& DynamicValue::getVec2 () const noexcept {
    return vec2_;
}

const float& DynamicValue::getFloat () const noexcept {
    return float_;
}

const int& DynamicValue::getInt () const noexcept {
    return int_;
}

const bool& DynamicValue::getBool () const noexcept {
    return bool_;
}

const std::string& DynamicValue::getString () const noexcept {
    return string_;
}

DynamicValue::UnderlyingType DynamicValue::getType () const noexcept {
    return type_;
}

std::string DynamicValue::toString () const {
    return scene_core::value_to_string (coreValue ());
}

void DynamicValue::set_numeric_mirrors (float value) {
    float_ = value;
    int_ = static_cast<int> (value);
    bool_ = value != 0.0F;
}

void DynamicValue::publish (scene_core::Value value) {
    observable_.assign (std::move (value));
}

void DynamicValue::update (float value) {
    ivec4_ = glm::ivec4 (static_cast<int> (value));
    ivec3_ = glm::ivec3 (static_cast<int> (value));
    ivec2_ = glm::ivec2 (static_cast<int> (value));
    vec4_ = glm::vec4 (value);
    vec3_ = glm::vec3 (value);
    vec2_ = glm::vec2 (value);
    set_numeric_mirrors (value);
    string_.clear ();
    type_ = Float;
    publish (value);
}

void DynamicValue::update (int value) {
    ivec4_ = glm::ivec4 (value);
    ivec3_ = glm::ivec3 (value);
    ivec2_ = glm::ivec2 (value);
    vec4_ = glm::vec4 (static_cast<float> (value));
    vec3_ = glm::vec3 (static_cast<float> (value));
    vec2_ = glm::vec2 (static_cast<float> (value));
    float_ = static_cast<float> (value);
    int_ = value;
    bool_ = value != 0;
    string_.clear ();
    type_ = Int;
    publish (static_cast<std::int32_t> (value));
}

void DynamicValue::update (bool value) {
    ivec4_ = glm::ivec4 (value ? 1 : 0);
    ivec3_ = glm::ivec3 (value ? 1 : 0);
    ivec2_ = glm::ivec2 (value ? 1 : 0);
    vec4_ = glm::vec4 (value ? 1.0F : 0.0F);
    vec3_ = glm::vec3 (value ? 1.0F : 0.0F);
    vec2_ = glm::vec2 (value ? 1.0F : 0.0F);
    float_ = value ? 1.0F : 0.0F;
    int_ = value ? 1 : 0;
    bool_ = value;
    string_.clear ();
    type_ = Boolean;
    publish (value);
}

void DynamicValue::update (const glm::vec2& value) {
    ivec4_ = glm::ivec4 (value, 0, 0);
    ivec3_ = glm::ivec3 (value, 0);
    ivec2_ = glm::ivec2 (value);
    vec4_ = glm::vec4 (value, 0.0F, 0.0F);
    vec3_ = glm::vec3 (value, 0.0F);
    vec2_ = value;
    set_numeric_mirrors (value.x);
    string_.clear ();
    type_ = Vec2;
    publish (scene_core::Float2 {value.x, value.y});
}

void DynamicValue::update (const glm::vec3& value) {
    ivec4_ = glm::ivec4 (value, 0);
    ivec3_ = glm::ivec3 (value);
    ivec2_ = glm::ivec2 (value);
    vec4_ = glm::vec4 (value, 0.0F);
    vec3_ = value;
    vec2_ = glm::vec2 (value);
    set_numeric_mirrors (value.x);
    string_.clear ();
    type_ = Vec3;
    publish (scene_core::Float3 {value.x, value.y, value.z});
}

void DynamicValue::update (const glm::vec4& value) {
    ivec4_ = glm::ivec4 (value);
    ivec3_ = glm::ivec3 (value);
    ivec2_ = glm::ivec2 (value);
    vec4_ = value;
    vec3_ = glm::vec3 (value);
    vec2_ = glm::vec2 (value);
    set_numeric_mirrors (value.x);
    string_.clear ();
    type_ = Vec4;
    publish (scene_core::Float4 {value.x, value.y, value.z, value.w});
}

void DynamicValue::update (const glm::ivec2& value) {
    ivec4_ = glm::ivec4 (value, 0, 0);
    ivec3_ = glm::ivec3 (value, 0);
    ivec2_ = value;
    vec4_ = glm::vec4 (value, 0, 0);
    vec3_ = glm::vec3 (value, 0);
    vec2_ = glm::vec2 (value);
    set_numeric_mirrors (static_cast<float> (value.x));
    string_.clear ();
    type_ = IVec2;
    publish (scene_core::Int2 {value.x, value.y});
}

void DynamicValue::update (const glm::ivec3& value) {
    ivec4_ = glm::ivec4 (value, 0);
    ivec3_ = value;
    ivec2_ = glm::ivec2 (value);
    vec4_ = glm::vec4 (value, 0);
    vec3_ = glm::vec3 (value);
    vec2_ = glm::vec2 (value);
    set_numeric_mirrors (static_cast<float> (value.x));
    string_.clear ();
    type_ = IVec3;
    publish (scene_core::Int3 {value.x, value.y, value.z});
}

void DynamicValue::update (const glm::ivec4& value) {
    ivec4_ = value;
    ivec3_ = glm::ivec3 (value);
    ivec2_ = glm::ivec2 (value);
    vec4_ = glm::vec4 (value);
    vec3_ = glm::vec3 (value);
    vec2_ = glm::vec2 (value);
    set_numeric_mirrors (static_cast<float> (value.x));
    string_.clear ();
    type_ = IVec4;
    publish (scene_core::Int4 {value.x, value.y, value.z, value.w});
}

void DynamicValue::update (const std::string& value) {
    ivec4_ = glm::ivec4 (0);
    ivec3_ = glm::ivec3 (0);
    ivec2_ = glm::ivec2 (0);
    vec4_ = glm::vec4 (0.0F);
    vec3_ = glm::vec3 (0.0F);
    vec2_ = glm::vec2 (0.0F);
    float_ = 0.0F;
    int_ = 0;
    bool_ = false;
    string_ = value;
    type_ = String;
    publish (value);
}

void DynamicValue::update (const DynamicValue& other) {
    if (condition_ && other.getType () == String) {
        update (other.getString () == condition_->condition);
        return;
    }
    updateCoreValue (other.coreValue ());
}

void DynamicValue::update () {
    ivec4_ = glm::ivec4 (0);
    ivec3_ = glm::ivec3 (0);
    ivec2_ = glm::ivec2 (0);
    vec4_ = glm::vec4 (0.0F);
    vec3_ = glm::vec3 (0.0F);
    vec2_ = glm::vec2 (0.0F);
    float_ = 0.0F;
    int_ = 0;
    bool_ = false;
    string_.clear ();
    type_ = Null;
    publish (std::monostate {});
}

DynamicValue::Disconnect DynamicValue::listen (const Listener& callback) {
    auto subscription = std::make_shared<scene_core::Subscription> (
        observable_.subscribe ([this, alive = alive_, callback] (const scene_core::Value&) {
            if (*alive) {
                callback (*this);
            }
        }));
    return [subscription] { subscription->reset (); };
}

void DynamicValue::connect (DynamicValue* other) {
    if (!other) {
        return;
    }
    connections_.push_back (other->listen ([this] (const DynamicValue& value) { update (value); }));
    update (*other);
}

void DynamicValue::disconnect () {
    for (auto& disconnect : connections_) {
        disconnect ();
    }
    connections_.clear ();
}

void DynamicValue::attachCondition (const ConditionInfo& condition) {
    condition_ = condition;
}

scene_core::Value DynamicValue::coreValue () const {
    switch (type_) {
        case IVec4: return scene_core::Int4 {ivec4_.x, ivec4_.y, ivec4_.z, ivec4_.w};
        case IVec3: return scene_core::Int3 {ivec3_.x, ivec3_.y, ivec3_.z};
        case IVec2: return scene_core::Int2 {ivec2_.x, ivec2_.y};
        case Vec4: return scene_core::Float4 {vec4_.x, vec4_.y, vec4_.z, vec4_.w};
        case Vec3: return scene_core::Float3 {vec3_.x, vec3_.y, vec3_.z};
        case Vec2: return scene_core::Float2 {vec2_.x, vec2_.y};
        case Float: return float_;
        case Int: return static_cast<std::int32_t> (int_);
        case Boolean: return bool_;
        case String: return string_;
        case Null: return std::monostate {};
    }
    return std::monostate {};
}

void DynamicValue::updateCoreValue (const scene_core::Value& value) {
    std::visit (
        [this] (const auto& item) {
            using Type = std::decay_t<decltype (item)>;
            if constexpr (std::is_same_v<Type, std::monostate>)
                DynamicValue::update ();
            else if constexpr (std::is_same_v<Type, scene_core::Int2>)
                DynamicValue::update (glm::ivec2 (item [0], item [1]));
            else if constexpr (std::is_same_v<Type, scene_core::Int3>)
                DynamicValue::update (glm::ivec3 (item [0], item [1], item [2]));
            else if constexpr (std::is_same_v<Type, scene_core::Int4>)
                DynamicValue::update (glm::ivec4 (item [0], item [1], item [2], item [3]));
            else if constexpr (std::is_same_v<Type, scene_core::Float2>)
                DynamicValue::update (glm::vec2 (item [0], item [1]));
            else if constexpr (std::is_same_v<Type, scene_core::Float3>)
                DynamicValue::update (glm::vec3 (item [0], item [1], item [2]));
            else if constexpr (std::is_same_v<Type, scene_core::Float4>)
                DynamicValue::update (glm::vec4 (item [0], item [1], item [2], item [3]));
            else if constexpr (std::is_same_v<Type, std::int32_t>)
                DynamicValue::update (static_cast<int> (item));
            else
                DynamicValue::update (item);
        },
        value);
}

Property::Property (PropertyData data) : PropertyData (std::move (data)) {}

std::string Property::dump () const {
    return name + " = " + toString ();
}

PropertySlider::PropertySlider (PropertyData data, SliderData slider_spec, float value) :
    Property (std::move (data)),
    slider (slider_spec) {
    DynamicValue::update (value);
}

void PropertySlider::update (const std::string& value) {
    scene_core::Property parsed (name, text, scene_core::PropertyKind::slider, coreValue (),
                                 scene_core::SliderSpec {slider.min, slider.max, slider.step});
    parsed.update_from_string (value);
    updateCoreValue (parsed.current ());
}

PropertyBoolean::PropertyBoolean (PropertyData data, bool value) : Property (std::move (data)) {
    DynamicValue::update (value);
}

void PropertyBoolean::update (const std::string& value) {
    scene_core::Property parsed (name, text, scene_core::PropertyKind::boolean, coreValue ());
    parsed.update_from_string (value);
    updateCoreValue (parsed.current ());
}

PropertyColor::PropertyColor (PropertyData data, const glm::vec3& value) : Property (std::move (data)) {
    DynamicValue::update (value);
}

void PropertyColor::update (const std::string& value) {
    scene_core::Property parsed (name, text, scene_core::PropertyKind::color, coreValue ());
    parsed.update_from_string (value);
    updateCoreValue (parsed.current ());
}

PropertyCombo::PropertyCombo (PropertyData data, ComboData combo_spec, std::string value) :
    Property (std::move (data)),
    combo (std::move (combo_spec)) {
    update (value);
}

void PropertyCombo::update (const std::string& value) {
    scene_core::ComboSpec spec;
    spec.label_to_value = combo.values;
    scene_core::Property parsed (name, text, scene_core::PropertyKind::combo, coreValue (), std::nullopt,
                                 std::move (spec));
    parsed.update_from_string (value);
    updateCoreValue (parsed.current ());
}

PropertyText::PropertyText (PropertyData data) : Property (std::move (data)) {
    DynamicValue::update (text);
}

void PropertyText::update (const std::string&) {}

std::string PropertyText::toString () const {
    return text;
}

PropertySceneTexture::PropertySceneTexture (PropertyData data, std::string value) : Property (std::move (data)) {
    DynamicValue::update (value);
}

void PropertySceneTexture::update (const std::string& value) {
    DynamicValue::update (value);
}

const std::string& PropertySceneTexture::value () const noexcept {
    return getString ();
}

PropertyFile::PropertyFile (PropertyData data, std::string value) : Property (std::move (data)) {
    DynamicValue::update (value);
}

void PropertyFile::update (const std::string& value) {
    DynamicValue::update (value);
}

const std::string& PropertyFile::value () const noexcept {
    return getString ();
}

PropertyTextInput::PropertyTextInput (PropertyData data, std::string value) : Property (std::move (data)) {
    DynamicValue::update (value);
}

void PropertyTextInput::update (const std::string& value) {
    DynamicValue::update (value);
}

Project::Project () = default;
Project::~Project () = default;
Project::Project (Project&&) noexcept = default;
Project& Project::operator= (Project&&) noexcept = default;

} // namespace WallpaperEngine::Data::Model

namespace WallpaperEngine::Data::Builders {

int VectorBuilder::preparseSize (const std::string& value) {
    const auto components = scene_core::parse_numeric_components (value, 2, 4);
    if (!components) {
        throw std::runtime_error ("invalid vector value: " + value);
    }
    return static_cast<int> (components->size ());
}

} // namespace WallpaperEngine::Data::Builders

namespace WallpaperEngine::FileSystem::Adapters {

Adapter::Adapter (std::shared_ptr<scene_core::AssetStore> store) : store_ (std::move (store)) {
    if (!store_) {
        throw std::invalid_argument ("filesystem adapter requires a store");
    }
}

Data::Utils::ReadStreamSharedPtr Adapter::open (const std::filesystem::path& path) const {
    return stream_from_asset (store_->load (path.generic_string ()));
}

bool Adapter::exists (const std::filesystem::path& path) const noexcept {
    return store_->contains (path.generic_string ());
}

std::filesystem::path Adapter::physicalPath (const std::filesystem::path& path) const {
    return store_->physical_path (path.generic_string ()).value_or (std::filesystem::path {});
}

const std::shared_ptr<scene_core::AssetStore>& Adapter::store () const noexcept {
    return store_;
}

VirtualAdapter::VirtualAdapter () : Adapter (std::make_shared<scene_core::MemoryStore> ()) {
    memory_ = std::static_pointer_cast<scene_core::MemoryStore> (store_);
}

void VirtualAdapter::add (const std::filesystem::path& path, const char* data) {
    memory_->put_text (path.generic_string (), data ? std::string_view (data) : std::string_view {});
}

void VirtualAdapter::add (const std::filesystem::path& path, const Data::JSON::JSON& data) {
    memory_->put_text (path.generic_string (), data.dump ());
}

void VirtualAdapter::add (const std::filesystem::path& path, const Text& data) {
    memory_->put_text (path.generic_string (), data);
}

} // namespace WallpaperEngine::FileSystem::Adapters

namespace WallpaperEngine::FileSystem {

Container::Container () :
    overlay_ (std::make_shared<scene_core::OverlayStore> ()),
    virtual_ (std::make_shared<Adapters::VirtualAdapter> ()) {
    overlay_->mount ("", virtual_->store ());
}

Data::Utils::ReadStreamSharedPtr Container::read (const std::filesystem::path& path) const {
    return stream_from_asset (overlay_->load (path.generic_string ()));
}

std::string Container::readString (const std::filesystem::path& path) const {
    return overlay_->load (path.generic_string ()).text ();
}

std::optional<Data::Utils::ReadOnlyFileView> Container::readFileView (const std::filesystem::path& path) const {
    try {
        const scene_core::ByteAsset asset = overlay_->load (path.generic_string ());
        if (!asset.storage) {
            return std::nullopt;
        }
        std::shared_ptr<const void> owner (asset.storage, static_cast<const void*> (asset.storage.get ()));
        const char* bytes = reinterpret_cast<const char*> (asset.storage->data ()) + asset.offset;
        return Data::Utils::ReadOnlyFileView {std::move (owner), bytes, asset.length};
    } catch (...) {
        return std::nullopt;
    }
}

std::filesystem::path Container::physicalPath (const std::filesystem::path& path) const {
    return overlay_->physical_path (path.generic_string ()).value_or (std::filesystem::path {});
}

Adapters::AdapterSharedPtr Container::mount (const std::filesystem::path& path,
                                             const std::filesystem::path& mountPoint) {
    std::shared_ptr<scene_core::AssetStore> store;
    if (std::filesystem::is_directory (path)) {
        store = std::make_shared<scene_core::DirectoryStore> (path);
    } else if (std::filesystem::is_regular_file (path)) {
        auto bytes = std::make_shared<const std::vector<std::byte>> (scene_core::read_binary_file (path));
        store = std::make_shared<scene_core::PackageStore> (scene_core::PackageArchive::parse (std::move (bytes)));
    } else {
        throw std::runtime_error ("mount source does not exist: " + path.string ());
    }
    auto adapter = std::make_shared<Adapters::Adapter> (store);
    overlay_->mount (mount_name (mountPoint), store);
    mounts_.push_back (adapter);
    return adapter;
}

Adapters::VirtualAdapter& Container::getVFS () const {
    return *virtual_;
}

std::shared_ptr<scene_core::OverlayStore> Container::store () const noexcept {
    return overlay_;
}

} // namespace WallpaperEngine::FileSystem

namespace WallpaperEngine::Assets {

AssetLocator::AssetLocator (ContainerUniquePtr filesystem) :
    filesystem_ (std::move (filesystem)),
    repository_ (filesystem_ ? filesystem_->store () : std::shared_ptr<scene_core::OverlayStore> {}),
    derivedOverlay_ (std::make_shared<scene_core::MemoryStore> ()) {
    if (!filesystem_) {
        throw std::invalid_argument ("AssetLocator requires a filesystem container");
    }
    // AssetLocator is constructed only after callers finish mounting source,
    // package and global stores. Mounting this last gives the derived namespace
    // explicit priority while keeping source stores immutable underneath it.
    filesystem_->store ()->mount ("", derivedOverlay_);
}

std::string AssetLocator::vertexShader (const std::filesystem::path& filename) const {
    return repository_.vertex_shader (filename.generic_string ());
}

std::string AssetLocator::fragmentShader (const std::filesystem::path& filename) const {
    return repository_.fragment_shader (filename.generic_string ());
}

std::string AssetLocator::includeShader (const std::filesystem::path& filename) const {
    return repository_.include_shader (filename.generic_string ());
}

Data::Utils::ReadStreamSharedPtr AssetLocator::texture (const std::filesystem::path& filename) const {
    return stream_from_asset (repository_.texture (filename.generic_string ()));
}

std::string AssetLocator::readString (const std::filesystem::path& filename) const {
    return repository_.read_text (filename.generic_string ());
}

Data::Utils::ReadStreamSharedPtr AssetLocator::read (const std::filesystem::path& path) const {
    return stream_from_asset (repository_.load (path.generic_string ()));
}

std::optional<Data::Utils::ReadOnlyFileView> AssetLocator::readFileView (const std::filesystem::path& path) const {
    return filesystem_->readFileView (path);
}

std::filesystem::path AssetLocator::physicalPath (const std::filesystem::path& path) const {
    return repository_.physical_path (path.generic_string ()).value_or (std::filesystem::path {});
}

void AssetLocator::replaceDerivedTextAssets (
    const std::vector<std::pair<std::filesystem::path, std::string>>& files) {
    std::map<std::string, std::vector<std::byte>> replacement;
    for (const auto& [path, text] : files) {
        std::vector<std::byte> bytes (text.size ());
        if (!text.empty ()) {
            std::memcpy (bytes.data (), text.data (), text.size ());
        }
        const std::string normalized = path.generic_string ();
        if (!replacement.emplace (normalized, std::move (bytes)).second) {
            throw std::invalid_argument ("duplicate derived asset path: " + normalized);
        }
    }
    derivedOverlay_->replace (std::move (replacement));
}

void AssetLocator::clearDerivedAssets () noexcept {
    derivedOverlay_->clear ();
}

std::size_t AssetLocator::derivedAssetCount () const noexcept {
    return derivedOverlay_->size ();
}

} // namespace WallpaperEngine::Assets

namespace WallpaperEngine::Data::Parsers {

Model::PropertySharedPtr PropertyParser::parse (const JSON& data, const std::string& name) {
    const auto parsed = scene_core::parse_property (core_json (data), name);
    if (!parsed) {
        return nullptr;
    }

    Model::PropertyData identity {parsed->name (), parsed->label ()};
    switch (parsed->kind ()) {
        case scene_core::PropertyKind::slider: {
            const auto& slider = parsed->slider ().value ();
            auto result = std::make_shared<Model::PropertySlider> (
                std::move (identity), Model::SliderData {slider.minimum, slider.maximum, slider.step}, 0.0F);
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::boolean: {
            auto result = std::make_shared<Model::PropertyBoolean> (std::move (identity), false);
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::color: {
            auto result = std::make_shared<Model::PropertyColor> (std::move (identity), glm::vec3 (0.0F));
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::combo: {
            Model::ComboData combo;
            combo.values = parsed->combo ().value ().label_to_value;
            auto result = std::make_shared<Model::PropertyCombo> (std::move (identity), std::move (combo), "");
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::text: return std::make_shared<Model::PropertyText> (std::move (identity));
        case scene_core::PropertyKind::scene_texture: {
            auto result = std::make_shared<Model::PropertySceneTexture> (std::move (identity), "");
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::file: {
            auto result = std::make_shared<Model::PropertyFile> (std::move (identity), "");
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::text_input: {
            auto result = std::make_shared<Model::PropertyTextInput> (std::move (identity), "");
            result->updateCoreValue (parsed->current ());
            return result;
        }
        case scene_core::PropertyKind::user_shortcut:
            return nullptr;
    }
    return nullptr;
}

Model::UserSettingUniquePtr UserSettingParser::parse (const JSON& data, const Model::Properties& properties) {
    scene_core::PropertyMap core_properties;
    core_properties.reserve (properties.size ());
    for (const auto& [name, property] : properties) {
        if (auto converted = core_property_for (property)) {
            core_properties.insert_or_assign (name, std::move (converted));
        }
    }

    scene_core::UserSetting parsed = scene_core::parse_user_setting (core_json (data), core_properties);
    auto result = std::make_unique<Model::UserSetting> ();
    result->value = std::make_unique<Model::DynamicValue> ();

    if (const auto source_name = setting_source_name (data)) {
        if (const auto source = properties.find (*source_name); source != properties.end ()) {
            result->property = source->second;
        }
    }
    if (parsed.condition) {
        result->condition = Model::ConditionInfo {parsed.condition->property_name, parsed.condition->expected_value};
    }
    if (result->property) {
        if (result->condition) {
            result->value->attachCondition (*result->condition);
        }
        result->value->connect (result->property.get ());
    }
    result->value->updateCoreValue (parsed.value.snapshot ());
    return result;
}

Assets::TextureUniquePtr TextureParser::parse (const Utils::BinaryReader& reader) {
    return parse (reader, TextureParseOptions {});
}

Assets::TextureUniquePtr TextureParser::parse (const Utils::BinaryReader& reader, const TextureParseOptions& options) {
    std::vector<std::byte> bytes = reader.remainingBytes ();
    scene_core::ByteReader core_reader (std::span<const std::byte> (bytes.data (), bytes.size ()), "texture");
    scene_core::TextureParseOptions core_options;
    core_options.mip_retention = options.mipmapRetention == TextureMipmapRetention::LargestPerImage
                                     ? scene_core::MipRetention::largest_per_image
                                     : scene_core::MipRetention::all;
    core_options.retain_compressed_bytes = options.retainCompressedData;
    return compatible_texture (scene_core::parse_texture (core_reader, core_options));
}

Assets::TextureUniquePtr TextureParser::parse (const Utils::BinaryReader& reader, const std::string& filename,
                                               MetadataLoader metadataLoader) {
    std::vector<std::byte> bytes = reader.remainingBytes ();
    scene_core::ByteReader core_reader (std::span<const std::byte> (bytes.data (), bytes.size ()), filename);
    const auto loader = [&metadataLoader] (std::string_view name) -> std::optional<std::string> {
        try {
            return metadataLoader (std::string (name));
        } catch (...) {
            return std::nullopt;
        }
    };
    return compatible_texture (scene_core::parse_texture (core_reader, filename, loader));
}

} // namespace WallpaperEngine::Data::Parsers
