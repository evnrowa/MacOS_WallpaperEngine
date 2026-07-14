// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace scene_core {

enum class DiagnosticLevel {
    debug,
    info,
    warning,
    error
};

struct Diagnostic final {
    DiagnosticLevel level = DiagnosticLevel::info;
    std::string message;
};

class DiagnosticSink final {
  public:
    using Consumer = std::function<void (const Diagnostic&)>;

    void add_consumer (Consumer consumer);
    void emit (DiagnosticLevel level, std::string message) const;

  private:
    mutable std::mutex mutex_;
    std::vector<Consumer> consumers_;
};

void report (DiagnosticSink* sink, DiagnosticLevel level, std::string message);

} // namespace scene_core
