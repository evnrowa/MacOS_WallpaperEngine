// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/diagnostics.hpp"
#include "scene_core/value.hpp"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace scene_core {

enum class PropertyKind {
    slider,
    boolean,
    color,
    combo,
    text,
    scene_texture,
    file,
    text_input,
    user_shortcut,
};

struct SliderSpec final {
    float minimum = 0.0F;
    float maximum = 0.0F;
    float step = 0.0F;
};

struct ComboSpec final {
    std::map<std::string, std::string> label_to_value;
};

class Property final {
  public:
    Property (std::string name, std::string label, PropertyKind kind, Value initial,
              std::optional<SliderSpec> slider = std::nullopt, std::optional<ComboSpec> combo = std::nullopt);

    [[nodiscard]] const std::string& name () const noexcept {
        return name_;
    }

    [[nodiscard]] const std::string& label () const noexcept {
        return label_;
    }

    [[nodiscard]] PropertyKind kind () const noexcept {
        return kind_;
    }

    [[nodiscard]] const std::optional<SliderSpec>& slider () const noexcept {
        return slider_;
    }

    [[nodiscard]] const std::optional<ComboSpec>& combo () const noexcept {
        return combo_;
    }

    [[nodiscard]] Value current () const {
        return value_.snapshot ();
    }

    [[nodiscard]] ObservableValue& observable () noexcept {
        return value_;
    }

    [[nodiscard]] const ObservableValue& observable () const noexcept {
        return value_;
    }

    void update_from_string (std::string_view input);

  private:
    std::string name_;
    std::string label_;
    PropertyKind kind_;
    std::optional<SliderSpec> slider_;
    std::optional<ComboSpec> combo_;
    ObservableValue value_;
};

using PropertyPtr = std::shared_ptr<Property>;
using PropertyMap = std::unordered_map<std::string, PropertyPtr>;

[[nodiscard]] PropertyPtr parse_property (const Json& data, std::string name, DiagnosticSink* diagnostics = nullptr);
[[nodiscard]] PropertyMap parse_properties (const Json& object, DiagnosticSink* diagnostics = nullptr);

} // namespace scene_core
