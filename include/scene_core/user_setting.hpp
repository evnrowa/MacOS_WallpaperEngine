// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/property.hpp"

#include <memory>
#include <optional>
#include <string>

namespace scene_core {

struct UserCondition final {
    std::string property_name;
    std::string expected_value;
};

struct UserSetting final {
    ObservableValue value;
    std::weak_ptr<Property> source;
    std::optional<UserCondition> condition;
    Subscription source_subscription;

    UserSetting () = default;
    UserSetting (const UserSetting&) = delete;
    UserSetting& operator= (const UserSetting&) = delete;
    UserSetting (UserSetting&&) noexcept = default;
    UserSetting& operator= (UserSetting&&) noexcept = default;
};

[[nodiscard]] UserSetting make_literal_setting (Value value);
[[nodiscard]] UserSetting parse_user_setting (const Json& data, const PropertyMap& properties,
                                              DiagnosticSink* diagnostics = nullptr);

} // namespace scene_core
