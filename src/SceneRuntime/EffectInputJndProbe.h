#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <memory>
#include <string>

namespace SceneRuntime {

// Default-off, observation-only probe for a structurally cacheable image
// effect chain. It summarizes the local input and the fully rendered output,
// then simulates whether a JND-gated cache reuse would have been visually
// safe. It never suppresses a draw or changes a render target.
class EffectInputJndProbe {
  public:
    enum class Stage : uint8_t {
        Input = 0,
        Output = 1,
    };

    static bool requested();

    explicit EffectInputJndProbe(id<MTLDevice> device);
    ~EffectInputJndProbe();

    EffectInputJndProbe(const EffectInputJndProbe&) = delete;
    EffectInputJndProbe& operator=(const EffectInputJndProbe&) = delete;

    bool ready() const;

    void noteEligibility(int objectId,
                         const std::string& objectName,
                         bool eligible,
                         bool inputDrivenSafe,
                         const std::string& reason,
                         int effectPasses,
                         uint64_t pixelPasses);

    bool encode(id<MTLCommandBuffer> commandBuffer,
                id<MTLTexture> texture,
                int objectId,
                const std::string& objectName,
                uint64_t frameIndex,
                Stage stage);

  private:
    struct Impl;
    std::shared_ptr<Impl> m_impl;
};

} // namespace SceneRuntime
