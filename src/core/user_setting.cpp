// SPDX-License-Identifier: Apache-2.0
#include "scene_core/user_setting.hpp"

#include "scene_core/errors.hpp"

#include <cctype>
#include <string_view>
#include <utility>
#include <vector>

namespace scene_core {

namespace {

[[nodiscard]] bool identifier_byte (char byte) noexcept {
    return std::isalnum (static_cast<unsigned char> (byte)) != 0 || byte == '_' || byte == '$';
}

[[nodiscard]] std::string trim (std::string_view value) {
    while (!value.empty () && std::isspace (static_cast<unsigned char> (value.front ())) != 0) {
        value.remove_prefix (1);
    }
    while (!value.empty () && std::isspace (static_cast<unsigned char> (value.back ())) != 0) {
        value.remove_suffix (1);
    }
    return std::string (value);
}

[[nodiscard]] std::size_t skip_quoted (std::string_view script, std::size_t position) {
    const char quote = script [position++];
    while (position < script.size ()) {
        if (script [position] == '\\') {
            position += std::min<std::size_t> (2, script.size () - position);
            continue;
        }
        if (script [position++] == quote) {
            break;
        }
    }
    return position;
}

[[nodiscard]] std::size_t skip_comment (std::string_view script, std::size_t position) {
    if (position + 1 >= script.size () || script [position] != '/') {
        return position;
    }
    if (script [position + 1] == '/') {
        position += 2;
        while (position < script.size () && script [position] != '\n') {
            ++position;
        }
        return position;
    }
    if (script [position + 1] == '*') {
        position += 2;
        while (position + 1 < script.size ()) {
            if (script [position] == '*' && script [position + 1] == '/') {
                return position + 2;
            }
            ++position;
        }
        return script.size ();
    }
    return position;
}

[[nodiscard]] std::optional<std::string_view> init_body (std::string_view script) {
    std::size_t search = 0;
    while ((search = script.find ("function", search)) != std::string_view::npos) {
        const std::size_t after_keyword = search + 8;
        if ((search != 0 && identifier_byte (script [search - 1])) ||
            (after_keyword < script.size () && identifier_byte (script [after_keyword]))) {
            search = after_keyword;
            continue;
        }
        std::size_t cursor = after_keyword;
        while (cursor < script.size () && std::isspace (static_cast<unsigned char> (script [cursor])) != 0) {
            ++cursor;
        }
        if (!script.substr (cursor).starts_with ("init") ||
            (cursor + 4 < script.size () && identifier_byte (script [cursor + 4]))) {
            search = after_keyword;
            continue;
        }

        std::size_t opening = std::string_view::npos;
        for (cursor += 4; cursor < script.size ();) {
            const char byte = script [cursor];
            if (byte == '\'' || byte == '"' || byte == '`') {
                cursor = skip_quoted (script, cursor);
                continue;
            }
            const std::size_t after_comment = skip_comment (script, cursor);
            if (after_comment != cursor) {
                cursor = after_comment;
                continue;
            }
            if (byte == '{') {
                opening = cursor;
                break;
            }
            ++cursor;
        }
        if (opening == std::string_view::npos) {
            return std::nullopt;
        }

        std::size_t depth = 0;
        for (cursor = opening; cursor < script.size ();) {
            const char byte = script [cursor];
            if (byte == '\'' || byte == '"' || byte == '`') {
                cursor = skip_quoted (script, cursor);
                continue;
            }
            const std::size_t after_comment = skip_comment (script, cursor);
            if (after_comment != cursor) {
                cursor = after_comment;
                continue;
            }
            if (byte == '{') {
                ++depth;
            } else if (byte == '}') {
                if (--depth == 0) {
                    return script.substr (opening + 1, cursor - opening - 1);
                }
            }
            ++cursor;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<bool> init_boolean_literal (std::string_view script) {
    const auto body = init_body (script);
    if (!body) {
        return std::nullopt;
    }

    std::vector<std::string> expressions;
    for (std::size_t cursor = 0; cursor < body->size ();) {
        const char byte = (*body) [cursor];
        if (byte == '\'' || byte == '"' || byte == '`') {
            cursor = skip_quoted (*body, cursor);
            continue;
        }
        const std::size_t after_comment = skip_comment (*body, cursor);
        if (after_comment != cursor) {
            cursor = after_comment;
            continue;
        }
        if (body->substr (cursor).starts_with ("return") && (cursor == 0 || !identifier_byte ((*body) [cursor - 1])) &&
            (cursor + 6 == body->size () || !identifier_byte ((*body) [cursor + 6]))) {
            std::size_t start = cursor + 6;
            while (start < body->size () && std::isspace (static_cast<unsigned char> ((*body) [start])) != 0) {
                ++start;
            }
            std::size_t end = start;
            while (end < body->size () && (*body) [end] != ';' && (*body) [end] != '\n') {
                ++end;
            }
            expressions.push_back (trim (body->substr (start, end - start)));
            cursor = end;
            continue;
        }
        ++cursor;
    }

    if (expressions.size () != 1) {
        return std::nullopt;
    }
    if (expressions.front () == "true") {
        return true;
    }
    if (expressions.front () == "false") {
        return false;
    }
    return std::nullopt;
}

} // namespace

UserSetting make_literal_setting (Value value) {
    UserSetting setting;
    setting.value.assign (std::move (value));
    return setting;
}

UserSetting parse_user_setting (const Json& data, const PropertyMap& properties, DiagnosticSink* diagnostics) {
    const Json* raw_value = std::addressof (data);
    std::shared_ptr<Property> source;
    std::optional<UserCondition> condition;
    std::optional<bool> script_literal;

    if (data.is_object ()) {
        raw_value = std::addressof (require_field (data, "value", "user setting"));

        if (const Json* script = optional_field (data, "script")) {
            report (diagnostics, DiagnosticLevel::warning,
                    "user setting contains a script; only a single literal "
                    "boolean return from function init() is evaluated");
            if (script->is_string ()) {
                script_literal = init_boolean_literal (script->get_ref<const std::string&> ());
            }
        }

        if (const Json* user = optional_field (data, "user")) {
            std::string source_name;
            if (user->is_string ()) {
                source_name = user->get<std::string> ();
            } else if (user->is_object ()) {
                source_name = require_as<std::string> (*user, "name", "conditional user setting");
                condition = UserCondition {source_name,
                                           require_as<std::string> (*user, "condition", "conditional user setting")};
            } else {
                throw Error (ErrorCode::malformed_data, "user setting 'user' field must be a string or object");
            }
            if (const auto iterator = properties.find (source_name); iterator != properties.end ()) {
                source = iterator->second;
            } else {
                report (diagnostics, DiagnosticLevel::warning,
                        "user setting references unknown property '" + source_name + "'");
            }
        }
    }

    UserSetting setting;
    setting.value.assign (value_from_json (*raw_value));
    setting.condition = condition;
    setting.source = source;

    if (source) {
        ObservableValue target = setting.value;
        auto apply = [target, condition] (const Value& incoming) mutable {
            if (condition) {
                target.assign (value_to_string (incoming) == condition->expected_value);
            } else {
                target.assign (incoming);
            }
        };
        setting.source_subscription = source->observable ().subscribe (apply);
        apply (source->current ());
    }

    if (script_literal && setting.value.kind () == ValueKind::boolean) {
        setting.value.assign (*script_literal);
    }
    return setting;
}

} // namespace scene_core
