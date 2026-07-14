// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/errors.hpp"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace scene_core {

using Json = nlohmann::json;

inline const Json& require_field (const Json& object, std::string_view key, std::string_view context) {
    if (!object.is_object ()) {
        throw Error (ErrorCode::malformed_data, std::string (context) + " must be a JSON object");
    }
    const auto iterator = object.find (std::string (key));
    if (iterator == object.end () || iterator->is_null ()) {
        throw Error (ErrorCode::malformed_data,
                     std::string (context) + " is missing required field '" + std::string (key) + "'");
    }
    return *iterator;
}

template <typename T> [[nodiscard]] T require_as (const Json& object, std::string_view key, std::string_view context) {
    try {
        return require_field (object, key, context).template get<T> ();
    } catch (const nlohmann::json::exception& exception) {
        throw Error (ErrorCode::malformed_data, std::string (context) + "." + std::string (key) +
                                                    " has the wrong JSON type: " + exception.what ());
    }
}

template <typename T>
[[nodiscard]] T field_or (const Json& object, std::string_view key, T fallback, std::string_view context) {
    if (!object.is_object ()) {
        throw Error (ErrorCode::malformed_data, std::string (context) + " must be a JSON object");
    }
    const auto iterator = object.find (std::string (key));
    if (iterator == object.end () || iterator->is_null ()) {
        return fallback;
    }
    try {
        return iterator->template get<T> ();
    } catch (const nlohmann::json::exception& exception) {
        throw Error (ErrorCode::malformed_data, std::string (context) + "." + std::string (key) +
                                                    " has the wrong JSON type: " + exception.what ());
    }
}

inline const Json* optional_field (const Json& object, std::string_view key) {
    if (!object.is_object ()) {
        return nullptr;
    }
    const auto iterator = object.find (std::string (key));
    return iterator == object.end () || iterator->is_null () ? nullptr : std::addressof (*iterator);
}

} // namespace scene_core
