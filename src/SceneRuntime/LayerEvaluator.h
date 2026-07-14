#pragma once

#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "EvaluatedScene.h"

namespace SceneRuntime {

struct SceneRuntime;

class LayerEvaluator {
  public:
    explicit LayerEvaluator(const SceneGraph& graph);

    [[nodiscard]] EvaluatedScene evaluate() const;
    [[nodiscard]] std::string dumpJson() const;

  private:
    const SceneGraph& m_graph;
};

[[nodiscard]] EvaluatedScene evaluateScene(const SceneRuntime& runtime);
[[nodiscard]] EvaluatedScene evaluateScene(const SceneRuntime& runtime, const SceneGraph& graph);
[[nodiscard]] std::string dumpSceneGraphJson(const SceneGraph& graph);
[[nodiscard]] std::string dumpEvaluatedSceneJson(const EvaluatedScene& scene);

} // namespace SceneRuntime
