// SPDX-License-Identifier: Apache-2.0
#include "scene_core/value.hpp"

#include "scene_core/errors.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace scene_core {

struct ObservableState final {
    mutable std::mutex mutex;
    Value value;
    std::uint64_t next_identifier = 1;
    std::unordered_map<std::uint64_t, ObservableValue::Listener> listeners;
};

namespace {

template <typename Vector> [[nodiscard]] std::string vector_string (const Vector& vector) {
    std::ostringstream output;
    output << std::setprecision (std::numeric_limits<double>::max_digits10);
    for (std::size_t index = 0; index < vector.size (); ++index) {
        if (index != 0) {
            output << ", ";
        }
        output << vector [index];
    }
    return output.str ();
}

template <std::size_t Size> [[nodiscard]] std::array<float, Size> float_array (const std::vector<double>& components) {
    std::array<float, Size> result {};
    for (std::size_t index = 0; index < Size; ++index) {
        if (components [index] < -std::numeric_limits<float>::max () ||
            components [index] > std::numeric_limits<float>::max ()) {
            throw Error (ErrorCode::malformed_data, "numeric vector component is outside float range");
        }
        result [index] = static_cast<float> (components [index]);
    }
    return result;
}

} // namespace

ValueKind value_kind (const Value& value) noexcept {
    return static_cast<ValueKind> (value.index ());
}

std::string value_to_string (const Value& value) {
    return std::visit (
        [] (const auto& item) -> std::string {
            using Type = std::decay_t<decltype (item)>;
            if constexpr (std::is_same_v<Type, std::monostate>) {
                return "null";
            } else if constexpr (std::is_same_v<Type, bool>) {
                return item ? "true" : "false";
            } else if constexpr (std::is_same_v<Type, std::string>) {
                return item;
            } else if constexpr (std::is_arithmetic_v<Type>) {
                std::ostringstream output;
                output << std::setprecision (std::numeric_limits<double>::max_digits10) << item;
                return output.str ();
            } else {
                return vector_string (item);
            }
        },
        value);
}

std::optional<float> value_as_float (const Value& value) noexcept {
    return std::visit (
        [] (const auto& item) -> std::optional<float> {
            using Type = std::decay_t<decltype (item)>;
            if constexpr (std::is_same_v<Type, float>) {
                return item;
            } else if constexpr (std::is_same_v<Type, std::int32_t>) {
                return static_cast<float> (item);
            } else if constexpr (std::is_same_v<Type, bool>) {
                return item ? 1.0F : 0.0F;
            } else if constexpr (std::is_same_v<Type, Int2> || std::is_same_v<Type, Int3> ||
                                 std::is_same_v<Type, Int4>) {
                return static_cast<float> (item [0]);
            } else if constexpr (std::is_same_v<Type, Float2> || std::is_same_v<Type, Float3> ||
                                 std::is_same_v<Type, Float4>) {
                return item [0];
            } else {
                return std::nullopt;
            }
        },
        value);
}

std::optional<bool> value_as_bool (const Value& value) noexcept {
    return std::visit (
        [] (const auto& item) -> std::optional<bool> {
            using Type = std::decay_t<decltype (item)>;
            if constexpr (std::is_same_v<Type, bool>) {
                return item;
            } else if constexpr (std::is_same_v<Type, float> || std::is_same_v<Type, std::int32_t>) {
                return item != 0;
            } else if constexpr (std::is_same_v<Type, Int2> || std::is_same_v<Type, Int3> ||
                                 std::is_same_v<Type, Int4> || std::is_same_v<Type, Float2> ||
                                 std::is_same_v<Type, Float3> || std::is_same_v<Type, Float4>) {
                return item [0] != 0;
            } else if constexpr (std::is_same_v<Type, std::string>) {
                if (item == "true" || item == "1") {
                    return true;
                }
                if (item == "false" || item == "0") {
                    return false;
                }
                return std::nullopt;
            } else {
                return std::nullopt;
            }
        },
        value);
}

std::optional<std::vector<double>> parse_numeric_components (std::string_view input, std::size_t minimum,
                                                             std::size_t maximum) {
    if (minimum > maximum) {
        return std::nullopt;
    }
    std::string normalized (input);
    for (char& character : normalized) {
        if (character == ',') {
            character = ' ';
        }
    }

    std::istringstream stream (normalized);
    std::vector<double> components;
    std::string token;
    while (stream >> token) {
        if (components.size () == maximum) {
            return std::nullopt;
        }
        char* end = nullptr;
        errno = 0;
        const double parsed = std::strtod (token.c_str (), &end);
        if (end != token.c_str () + token.size () || errno == ERANGE || !std::isfinite (parsed)) {
            return std::nullopt;
        }
        components.push_back (parsed);
    }
    if (components.size () < minimum || components.size () > maximum) {
        return std::nullopt;
    }
    return components;
}

Value value_from_json (const Json& value) {
    if (value.is_null ()) {
        return std::monostate {};
    }
    if (value.is_boolean ()) {
        return value.get<bool> ();
    }
    if (value.is_number_unsigned ()) {
        const auto parsed = value.get<std::uint64_t> ();
        if (parsed > static_cast<std::uint64_t> (std::numeric_limits<std::int32_t>::max ())) {
            throw Error (ErrorCode::malformed_data, "JSON integer is outside 32-bit range");
        }
        return static_cast<std::int32_t> (parsed);
    }
    if (value.is_number_integer ()) {
        const auto parsed = value.get<std::int64_t> ();
        if (parsed < std::numeric_limits<std::int32_t>::min () || parsed > std::numeric_limits<std::int32_t>::max ()) {
            throw Error (ErrorCode::malformed_data, "JSON integer is outside 32-bit range");
        }
        return static_cast<std::int32_t> (parsed);
    }
    if (value.is_number_float ()) {
        const double parsed = value.get<double> ();
        if (!std::isfinite (parsed) || parsed < -std::numeric_limits<float>::max () ||
            parsed > std::numeric_limits<float>::max ()) {
            throw Error (ErrorCode::malformed_data, "JSON number is outside finite float range");
        }
        return static_cast<float> (parsed);
    }
    if (value.is_string ()) {
        const std::string text = value.get<std::string> ();
        const auto components = parse_numeric_components (text, 2, 4);
        if (!components) {
            return text;
        }
        if (components->size () == 2) {
            return float_array<2> (*components);
        }
        if (components->size () == 3) {
            return float_array<3> (*components);
        }
        return float_array<4> (*components);
    }
    if (value.is_array () && value.size () >= 2 && value.size () <= 4) {
        std::vector<double> components;
        components.reserve (value.size ());
        for (const auto& component : value) {
            if (!component.is_number ()) {
                throw Error (ErrorCode::malformed_data, "JSON vector arrays must contain only numbers");
            }
            const double parsed = component.get<double> ();
            if (!std::isfinite (parsed)) {
                throw Error (ErrorCode::malformed_data, "JSON vector arrays must contain finite numbers");
            }
            components.push_back (parsed);
        }
        if (components.size () == 2) {
            return float_array<2> (components);
        }
        if (components.size () == 3) {
            return float_array<3> (components);
        }
        return float_array<4> (components);
    }
    throw Error (ErrorCode::unsupported, "JSON value cannot be represented as a scene value");
}

Subscription::Subscription (Subscription&& other) noexcept :
    state_ (std::move (other.state_)),
    identifier_ (std::exchange (other.identifier_, 0)) {}

Subscription& Subscription::operator= (Subscription&& other) noexcept {
    if (this != &other) {
        reset ();
        state_ = std::move (other.state_);
        identifier_ = std::exchange (other.identifier_, 0);
    }
    return *this;
}

Subscription::~Subscription () {
    reset ();
}

void Subscription::reset () noexcept {
    if (identifier_ == 0) {
        return;
    }
    if (const auto state = state_.lock ()) {
        std::lock_guard lock (state->mutex);
        state->listeners.erase (identifier_);
    }
    identifier_ = 0;
    state_.reset ();
}

ObservableValue::ObservableValue () : state_ (std::make_shared<ObservableState> ()) {}

ObservableValue::ObservableValue (Value initial) : state_ (std::make_shared<ObservableState> ()) {
    state_->value = std::move (initial);
}

Value ObservableValue::snapshot () const {
    std::lock_guard lock (state_->mutex);
    return state_->value;
}

ValueKind ObservableValue::kind () const {
    return value_kind (snapshot ());
}

void ObservableValue::assign (Value value) {
    std::vector<Listener> listeners;
    Value snapshot;
    {
        std::lock_guard lock (state_->mutex);
        state_->value = std::move (value);
        snapshot = state_->value;
        listeners.reserve (state_->listeners.size ());
        for (const auto& [identifier, listener] : state_->listeners) {
            static_cast<void> (identifier);
            listeners.push_back (listener);
        }
    }
    for (const auto& listener : listeners) {
        listener (snapshot);
    }
}

Subscription ObservableValue::subscribe (Listener listener) const {
    if (!listener) {
        return {};
    }
    std::lock_guard lock (state_->mutex);
    const std::uint64_t identifier = state_->next_identifier++;
    state_->listeners.emplace (identifier, std::move (listener));
    return {state_, identifier};
}

} // namespace scene_core
