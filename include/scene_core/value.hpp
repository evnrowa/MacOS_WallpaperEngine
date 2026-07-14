// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/json_support.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace scene_core {

using Int2 = std::array<std::int32_t, 2>;
using Int3 = std::array<std::int32_t, 3>;
using Int4 = std::array<std::int32_t, 4>;
using Float2 = std::array<float, 2>;
using Float3 = std::array<float, 3>;
using Float4 = std::array<float, 4>;

using Value =
    std::variant<std::monostate, Int2, Int3, Int4, Float2, Float3, Float4, float, std::int32_t, bool, std::string>;

enum class ValueKind {
    null,
    int2,
    int3,
    int4,
    float2,
    float3,
    float4,
    floating,
    integer,
    boolean,
    string,
};

[[nodiscard]] ValueKind value_kind (const Value& value) noexcept;
[[nodiscard]] std::string value_to_string (const Value& value);
[[nodiscard]] std::optional<float> value_as_float (const Value& value) noexcept;
[[nodiscard]] std::optional<bool> value_as_bool (const Value& value) noexcept;
[[nodiscard]] std::optional<std::vector<double>> parse_numeric_components (std::string_view input, std::size_t minimum,
                                                                           std::size_t maximum);
[[nodiscard]] Value value_from_json (const Json& value);

struct ObservableState;

class Subscription final {
  public:
    Subscription () = default;
    Subscription (const Subscription&) = delete;
    Subscription& operator= (const Subscription&) = delete;
    Subscription (Subscription&& other) noexcept;
    Subscription& operator= (Subscription&& other) noexcept;
    ~Subscription ();

    void reset () noexcept;

    [[nodiscard]] bool active () const noexcept {
        return identifier_ != 0;
    }

  private:
    friend class ObservableValue;

    Subscription (std::weak_ptr<ObservableState> state, std::uint64_t identifier) :
        state_ (std::move (state)),
        identifier_ (identifier) {}

    std::weak_ptr<ObservableState> state_;
    std::uint64_t identifier_ = 0;
};

class ObservableValue final {
  public:
    using Listener = std::function<void (const Value&)>;

    ObservableValue ();
    explicit ObservableValue (Value initial);

    [[nodiscard]] Value snapshot () const;
    [[nodiscard]] ValueKind kind () const;
    void assign (Value value);
    [[nodiscard]] Subscription subscribe (Listener listener) const;

  private:
    std::shared_ptr<ObservableState> state_;
};

} // namespace scene_core
