// SPDX-License-Identifier: Apache-2.0
#include "scene_core/property.hpp"

#include "scene_core/errors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <utility>

namespace scene_core {

namespace {

[[nodiscard]] std::string lowercase (std::string_view value) {
    std::string result (value);
    std::transform (result.begin (), result.end (), result.begin (),
                    [] (char byte) { return static_cast<char> (std::tolower (static_cast<unsigned char> (byte))); });
    return result;
}

[[nodiscard]] float parse_float (std::string_view input, std::string_view context) {
    const auto values = parse_numeric_components (input, 1, 1);
    if (!values || values->front () < -std::numeric_limits<float>::max () ||
        values->front () > std::numeric_limits<float>::max ()) {
        throw Error (ErrorCode::malformed_data, std::string (context) + " is not a finite float");
    }
    return static_cast<float> (values->front ());
}

[[nodiscard]] int hex_digit (char byte) {
    if (byte >= '0' && byte <= '9') {
        return byte - '0';
    }
    if (byte >= 'a' && byte <= 'f') {
        return 10 + byte - 'a';
    }
    if (byte >= 'A' && byte <= 'F') {
        return 10 + byte - 'A';
    }
    return -1;
}

[[nodiscard]] Float3 parse_color (std::string_view input) {
    if (!input.empty () && input.front () == '#') {
        const std::string_view digits = input.substr (1);
        if (digits.size () != 3 && digits.size () != 4 && digits.size () != 6 && digits.size () != 8) {
            throw Error (ErrorCode::malformed_data, "hex color must use RGB, RGBA, RRGGBB, or RRGGBBAA");
        }
        Float3 color {};
        for (std::size_t channel = 0; channel < 3; ++channel) {
            int byte = 0;
            if (digits.size () <= 4) {
                const int digit = hex_digit (digits [channel]);
                if (digit < 0) {
                    throw Error (ErrorCode::malformed_data, "hex color contains a non-hexadecimal digit");
                }
                byte = digit * 17;
            } else {
                const int high = hex_digit (digits [channel * 2]);
                const int low = hex_digit (digits [channel * 2 + 1]);
                if (high < 0 || low < 0) {
                    throw Error (ErrorCode::malformed_data, "hex color contains a non-hexadecimal digit");
                }
                byte = high * 16 + low;
            }
            color [channel] = static_cast<float> (byte) / 255.0F;
        }
        return color;
    }

    const auto components = parse_numeric_components (input, 3, 3);
    if (!components) {
        throw Error (ErrorCode::malformed_data, "color must contain exactly three numeric components");
    }
    bool integer_components = true;
    bool byte_range = false;
    for (double component : *components) {
        integer_components = integer_components && std::floor (component) == component;
        byte_range = byte_range || component > 1.0;
    }

    Float3 result {};
    for (std::size_t channel = 0; channel < 3; ++channel) {
        double component = components->at (channel);
        if (integer_components && byte_range) {
            if (component < 0.0 || component > 255.0) {
                throw Error (ErrorCode::malformed_data, "integer color component is outside byte range");
            }
            component /= 255.0;
        }
        if (component < 0.0 || component > 1.0) {
            throw Error (ErrorCode::malformed_data, "normalized color component is outside [0, 1]");
        }
        result [channel] = static_cast<float> (component);
    }
    return result;
}

[[nodiscard]] std::string scalar_text (const Json& value, std::string_view context) {
    if (value.is_string ()) {
        return value.get<std::string> ();
    }
    if (value.is_number_integer ()) {
        return std::to_string (value.get<std::int64_t> ());
    }
    if (value.is_number_unsigned ()) {
        return std::to_string (value.get<std::uint64_t> ());
    }
    if (value.is_boolean ()) {
        return value.get<bool> () ? "true" : "false";
    }
    if (value.is_number_float ()) {
        return value.dump ();
    }
    throw Error (ErrorCode::malformed_data, std::string (context) + " must be a scalar JSON value");
}

} // namespace

Property::Property (std::string name, std::string label, PropertyKind kind, Value initial,
                    std::optional<SliderSpec> slider, std::optional<ComboSpec> combo) :
    name_ (std::move (name)),
    label_ (std::move (label)),
    kind_ (kind),
    slider_ (std::move (slider)),
    combo_ (std::move (combo)),
    value_ (std::move (initial)) {}

void Property::update_from_string (std::string_view input) {
    switch (kind_) {
        case PropertyKind::slider: value_.assign (parse_float (input, "slider value")); return;
        case PropertyKind::boolean: {
            const std::string normalized = lowercase (input);
            if (normalized == "true" || normalized == "1") {
                value_.assign (true);
                return;
            }
            if (normalized == "false" || normalized == "0") {
                value_.assign (false);
                return;
            }
            throw Error (ErrorCode::malformed_data, "boolean property accepts true, false, 1, or 0");
        }
        case PropertyKind::color: value_.assign (parse_color (input)); return;
        case PropertyKind::combo: {
            std::string selected (input);
            if (combo_) {
                const auto iterator = combo_->label_to_value.find (selected);
                if (iterator != combo_->label_to_value.end ()) {
                    selected = iterator->second;
                }
            }
            value_.assign (std::move (selected));
            return;
        }
        case PropertyKind::text: return;
        case PropertyKind::scene_texture:
        case PropertyKind::file:
        case PropertyKind::text_input:
        case PropertyKind::user_shortcut: value_.assign (std::string (input)); return;
    }
}

PropertyPtr parse_property (const Json& data, std::string name, DiagnosticSink* diagnostics) {
    if (!data.is_object ()) {
        throw Error (ErrorCode::malformed_data, "property '" + name + "' must be an object");
    }
    const std::string type =
        lowercase (field_or<std::string> (data, "type", "group", "property '" + name + "'"));
    if (type == "group") {
        return nullptr;
    }

    const std::string label = field_or<std::string> (data, "text", "", "property '" + name + "'");
    const std::string context = "property '" + name + "'";

    if (type == "slider") {
        const SliderSpec spec {field_or<float> (data, "min", 0.0F, context),
                               field_or<float> (data, "max", 0.0F, context),
                               field_or<float> (data, "step", 0.0F, context)};
        const float initial = require_as<float> (data, "value", context);
        return std::make_shared<Property> (std::move (name), label, PropertyKind::slider, initial, spec);
    }
    if (type == "bool") {
        return std::make_shared<Property> (std::move (name), label, PropertyKind::boolean,
                                           require_as<bool> (data, "value", context));
    }
    if (type == "color") {
        const Json& raw = require_field (data, "value", context);
        std::string text;
        if (raw.is_string ()) {
            text = raw.get<std::string> ();
        } else if (raw.is_array () && raw.size () == 3) {
            text = raw [0].dump () + " " + raw [1].dump () + " " + raw [2].dump ();
        } else {
            throw Error (ErrorCode::malformed_data, context + ".value must be a color string or array");
        }
        return std::make_shared<Property> (std::move (name), label, PropertyKind::color, parse_color (text));
    }
    if (type == "combo") {
        const Json& options = require_field (data, "options", context);
        if (!options.is_array ()) {
            throw Error (ErrorCode::malformed_data, context + ".options must be an array");
        }
        ComboSpec combo;
        for (const auto& option : options) {
            if (!option.is_object ()) {
                continue;
            }
            const std::string option_label = require_as<std::string> (option, "label", "combo option");
            combo.label_to_value.insert_or_assign (
                option_label, scalar_text (require_field (option, "value", "combo option"), "combo option value"));
        }
        const std::string initial = scalar_text (require_field (data, "value", context), context + ".value");
        auto property = std::make_shared<Property> (std::move (name), label, PropertyKind::combo, std::string {},
                                                    std::nullopt, combo);
        property->update_from_string (initial);
        return property;
    }
    if (type == "text") {
        return std::make_shared<Property> (std::move (name), label, PropertyKind::text, label);
    }
    if (type == "scenetexture") {
        return std::make_shared<Property> (std::move (name), label, PropertyKind::scene_texture,
                                           require_as<std::string> (data, "value", context));
    }
    if (type == "file") {
        return std::make_shared<Property> (std::move (name), label, PropertyKind::file,
                                           field_or<std::string> (data, "value", "", context));
    }
    if (type == "textinput") {
        return std::make_shared<Property> (std::move (name), label, PropertyKind::text_input,
                                           scalar_text (require_field (data, "value", context), context + ".value"));
    }
    if (type == "usershortcut") {
        return std::make_shared<Property> (std::move (name), label, PropertyKind::user_shortcut,
                                           require_as<std::string> (data, "value", context));
    }

    report (diagnostics, DiagnosticLevel::warning, "ignoring unsupported property type '" + type + "' for " + name);
    return nullptr;
}

PropertyMap parse_properties (const Json& object, DiagnosticSink* diagnostics) {
    if (!object.is_object ()) {
        throw Error (ErrorCode::malformed_data, "property collection must be a JSON object");
    }
    PropertyMap properties;
    properties.reserve (object.size ());
    for (auto iterator = object.begin (); iterator != object.end (); ++iterator) {
        if (auto property = parse_property (iterator.value (), iterator.key (), diagnostics)) {
            properties.insert_or_assign (iterator.key (), std::move (property));
        }
    }
    return properties;
}

} // namespace scene_core
