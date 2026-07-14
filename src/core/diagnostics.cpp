// SPDX-License-Identifier: Apache-2.0
#include "scene_core/diagnostics.hpp"

#include <utility>

namespace scene_core {

void DiagnosticSink::add_consumer (Consumer consumer) {
    if (!consumer) {
        return;
    }
    std::lock_guard lock (mutex_);
    consumers_.push_back (std::move (consumer));
}

void DiagnosticSink::emit (DiagnosticLevel level, std::string message) const {
    std::vector<Consumer> consumers;
    {
        std::lock_guard lock (mutex_);
        consumers = consumers_;
    }
    const Diagnostic diagnostic {level, std::move (message)};
    for (const auto& consumer : consumers) {
        consumer (diagnostic);
    }
}

void report (DiagnosticSink* sink, DiagnosticLevel level, std::string message) {
    if (sink != nullptr) {
        sink->emit (level, std::move (message));
    }
}

} // namespace scene_core
