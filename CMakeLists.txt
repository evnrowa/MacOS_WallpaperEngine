cmake_minimum_required(VERSION 3.25)

project(scene_macos VERSION 0.3.0 LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "scene_macos is a macOS-only project")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(SCENE_MACOS_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum supported macOS version")
set(CMAKE_OSX_DEPLOYMENT_TARGET "${SCENE_MACOS_DEPLOYMENT_TARGET}" CACHE STRING
    "Minimum supported macOS version" FORCE)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output")

option(SCENE_MACOS_BUILD_APP "Build the native SwiftUI application" ON)
option(SCENE_MACOS_ADHOC_SIGN "Ad-hoc sign JavaScriptCore consumers" ON)

if(CMAKE_OSX_ARCHITECTURES)
    list(GET CMAKE_OSX_ARCHITECTURES 0 SCENE_MACOS_ARCH)
elseif(CMAKE_SYSTEM_PROCESSOR)
    set(SCENE_MACOS_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
else()
    set(SCENE_MACOS_ARCH "arm64")
endif()
set(SCENE_MACOS_SWIFT_TARGET
    "${SCENE_MACOS_ARCH}-apple-macos${SCENE_MACOS_DEPLOYMENT_TARGET}")

add_library(scene_macos_glm INTERFACE)
target_include_directories(scene_macos_glm INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glm")
add_library(glm::glm ALIAS scene_macos_glm)

add_library(scene_macos_nlohmann_json INTERFACE)
target_include_directories(scene_macos_nlohmann_json INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann_json/include")
add_library(nlohmann_json::nlohmann_json ALIAS scene_macos_nlohmann_json)

add_subdirectory(third_party/lz4 EXCLUDE_FROM_ALL)

# The shader compiler and translator are third-party components. They retain
# their own licenses under third_party/ and are not relicensed by this project.
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_JS OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)

set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_MSL ON CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_GLSL ON CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_UTIL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)

add_subdirectory(third_party/glslang EXCLUDE_FROM_ALL)
add_subdirectory(third_party/spirv-cross EXCLUDE_FROM_ALL)

add_library(scene_core STATIC
    src/core/asset_repository.cpp
    src/core/asset_store.cpp
    src/core/byte_reader.cpp
    src/core/diagnostics.cpp
    src/core/package.cpp
    src/core/property.cpp
    src/core/texture.cpp
    src/core/user_setting.cpp
    src/core/value.cpp)
target_include_directories(scene_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(scene_core
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE lz4_static)
target_compile_options(scene_core PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)

# This project-authored facade preserves the renderer-facing API while delegating all
# audited data, package, property, setting and texture behavior to scene_core.
add_library(scene_macos_compat STATIC
    compat/src/legacy_api.cpp)
target_include_directories(scene_macos_compat
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/compat"
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(scene_macos_compat
    PUBLIC
        scene_core
        glm::glm
        nlohmann_json::nlohmann_json)
target_compile_options(scene_macos_compat PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)

# Compatibility include names are intentionally retained so that the already
# completed project-authored renderer can be migrated without a feature rewrite.
include_directories(BEFORE
    "${CMAKE_CURRENT_SOURCE_DIR}/compat"
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
include_directories(
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glslang"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/spirv-cross")

set(SCENE_PROJECT_DATA_SOURCES
    src/compat/PuppetParser.cpp)

set(SCENE_RUNTIME_COMMON_SOURCES
    src/Metal/RenderTargetPool.mm
    src/Metal/MetalPipelineCache.mm
    src/Metal/MetalShaderLibrary.mm
    src/Metal/PremulAlphaMode.mm
    src/Metal/UniformRing.mm
    src/Metal/WEEffectPipelineCache.mm
    src/Metal/EffectDomainTransform.cpp
    src/Metal/PuppetEffectCompactAtlas.mm
    src/Metal/PuppetSparseEffectCache.mm
    src/Metal/WEEffectAlphaDomainRewrites.cpp
    src/Metal/WEEffectPremulRewrites.cpp
    src/Metal/ShaderMotionInjection.cpp

    src/Assets/TextureLoader.mm

    src/SceneRuntime/LayerEvaluator.cpp
    src/SceneRuntime/LayerEvaluatorProfile.cpp
    src/SceneRuntime/LayerRenderStrategy.cpp
    src/SceneRuntime/SceneAnimation.cpp
    src/SceneRuntime/SceneTransformAnimation.cpp
    src/SceneRuntime/SceneConstantAnimation.cpp
    src/SceneRuntime/SceneScriptAnimation.cpp
    src/SceneRuntime/SceneScriptAnimationReadback.cpp
    src/SceneRuntime/SceneScriptSharedState.cpp
    src/SceneRuntime/ParticleInstanceScriptBindings.cpp
    src/SceneRuntime/SceneScriptPreparedBindings.cpp
    src/SceneRuntime/SceneScriptLayerBindings.cpp
    src/SceneRuntime/SceneShaderMetadata.cpp
    src/SceneRuntime/SceneTimeStage.cpp
    src/SceneRuntime/SceneModelGeometry.cpp
    src/SceneRuntime/SceneModelMaterialCombos.cpp
    src/SceneRuntime/SceneCameraMatrices.cpp
    src/SceneRuntime/SceneBillboardProjection.cpp
    src/SceneRuntime/SceneReflectionCapture.mm
    src/SceneRuntime/SceneLoader.cpp
    src/SceneRuntime/SceneGraph.cpp
    src/SceneRuntime/TransformResolver.cpp
    src/SceneRuntime/SceneMediaScriptIntegration.mm
    src/SceneRuntime/SceneScriptRuntimeBridge.cpp
    src/SceneRuntime/SceneRenderer.mm
    src/SceneRuntime/SceneRendererSceneEncoders.mm
    src/SceneRuntime/SceneRendererComposeDispatch.mm
    src/SceneRuntime/SceneRendererComposeGroup.mm
    src/SceneRuntime/SceneRendererComposePasses.mm
    src/SceneRuntime/SceneRendererCursorEvents.mm
    src/SceneRuntime/SceneRendererDeferredComposites.mm
    src/SceneRuntime/SceneRendererDeferredFinalROI.mm
    src/SceneRuntime/SceneRendererFrameFinalize.mm
    src/SceneRuntime/SceneRendererFrameObjects.mm
    src/SceneRuntime/SceneRendererFramePlan.mm
    src/SceneRuntime/SceneRendererFrameSetup.mm
    src/SceneRuntime/SceneRendererFrameUpdate.mm
    src/SceneRuntime/SceneRendererLifecycle.mm
    src/SceneRuntime/SceneRendererTextureBindings.mm
    src/SceneRuntime/SceneRendererDraw.mm
    src/SceneRuntime/SceneRendererNativeDraw.mm
    src/SceneRuntime/SceneRendererWEBuiltinUniforms.mm
    src/SceneRuntime/SceneRendererWEPlainUniforms.mm
    src/SceneRuntime/SceneRendererWETextureBindings.mm
    src/SceneRuntime/SceneRendererWEVertexGeometry.mm
    src/SceneRuntime/SceneRendererBloomPost.mm
    src/SceneRuntime/SceneDirectionalShadow.mm
    src/SceneRuntime/SceneRendererModels.mm
    src/SceneRuntime/SceneRendererDynamicLayers.mm
    src/SceneRuntime/EffectInputJndProbe.mm
    src/SceneRuntime/EffectOptimization/EffectOptimizationTypes.cpp
    src/SceneRuntime/EffectOptimization/EffectSourceIdentity.cpp
    src/SceneRuntime/EffectOptimization/EffectCandidateRegistry.cpp
    src/SceneRuntime/EffectOptimization/DerivedEffectVariantCache.cpp
    src/SceneRuntime/EffectOptimization/FrameUniformLiftLowering.cpp
    src/SceneRuntime/EffectOptimization/EffectOptimizer.cpp
    src/SceneRuntime/EffectOptimization/EffectOptimizationSceneBoundary.cpp
    src/SceneRuntime/EffectOptimization/EffectOptimizationMetalPreflight.mm
    src/SceneRuntime/EffectOptimization/EffectOptimizedSceneLoader.mm
    src/SceneRuntime/SceneRendererEffectGeometry.mm
    src/SceneRuntime/SceneRendererEffectMotion.mm
    src/SceneRuntime/SceneRendererEffectPassStages.mm
    src/SceneRuntime/SceneRendererEffectPingTargets.mm
    src/SceneRuntime/SceneRendererEffectSubrectRemap.mm
    src/SceneRuntime/SceneRendererImageAlphaPolicy.mm
    src/SceneRuntime/SceneRendererImageDirectScene.mm
    src/SceneRuntime/SceneRendererImageObject.mm
    src/SceneRuntime/SceneRendererPuppetEffectCompact.mm
    src/SceneRuntime/SceneRendererPuppetSparseEffect.mm
    src/SceneRuntime/SceneRendererMaterialPrepassCache.mm
    src/SceneRuntime/SceneRendererPassthroughDeferredFinal.mm
    src/SceneRuntime/SceneRendererPassthroughObjectSpace.mm
    src/SceneRuntime/SceneRendererPassthroughOwnerEffects.mm
    src/SceneRuntime/SceneRendererPassthroughSceneEffects.mm
    src/SceneRuntime/SceneRendererPassthroughSceneFetch.mm
    src/SceneRuntime/SceneRendererPuppetAlbedo.mm
    src/SceneRuntime/SceneRendererPuppetClipGraph.mm
    src/SceneRuntime/SceneRendererPuppetSkinning.mm
    src/SceneRuntime/TextLayerRenderer.mm
    src/SceneRuntime/SceneRendererParticles.mm
    src/SceneRuntime/SceneRendererEffectProfile.mm
    src/SceneRuntime/SceneShaderPassPredicates.cpp
    src/SceneRuntime/Script/WEScriptHostTransform.cpp
    src/SceneRuntime/Script/WEScriptPrelude.mm
    src/SceneRuntime/Script/WEScriptRuntime.mm
    src/SceneRuntime/PuppetAnimationController.mm
    src/SceneRuntime/PuppetEffectDomainPlan.cpp
    src/SceneRuntime/EffectSampleReach.cpp
    src/SceneRuntime/StaticMaskSupport.cpp
    src/SceneRuntime/PuppetEffectDependencyPlan.cpp
    src/SceneRuntime/PuppetEffectRuntimePlan.cpp
    src/SceneRuntime/PuppetSparseEffectPlan.cpp
    src/SceneRuntime/PuppetEffectGenerationState.cpp
    src/SceneRuntime/PuppetEffectDirtyTracker.cpp
    src/SceneRuntime/PuppetSparseEffectScheduler.cpp
    src/SceneRuntime/PuppetEffectCheckpointPolicy.cpp
    src/SceneRuntime/PuppetEffectDomainAudit.cpp

    ${SCENE_PROJECT_DATA_SOURCES})

set(SCENE_RUNTIME_LIBRARIES
    scene_macos_compat
    glm::glm
    nlohmann_json::nlohmann_json
    glslang
    glslang-default-resource-limits
    SPIRV
    spirv-cross-msl
    "-framework Cocoa"
    "-framework Accelerate"
    "-framework Metal"
    "-framework MetalFX"
    "-framework QuartzCore"
    "-framework MetalKit"
    "-framework CoreVideo"
    "-framework IOSurface"
    "-framework CoreGraphics"
    "-framework CoreAudio"
    "-framework ImageIO"
    "-framework AVFoundation"
    "-framework CoreMedia"
    "-framework AudioToolbox"
    "-framework CoreFoundation"
    "-framework JavaScriptCore")

function(scene_macos_configure_runtime_target target)
    target_compile_definitions(${target} PRIVATE ERRORONLY=0 DEMOMODE=0)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(${target} PRIVATE ${SCENE_RUNTIME_LIBRARIES})
    set_target_properties(${target} PROPERTIES
        MACOSX_DEPLOYMENT_TARGET "${SCENE_MACOS_DEPLOYMENT_TARGET}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/output")
endfunction()

if(SCENE_MACOS_BUILD_APP)
    enable_language(Swift)
    set(SCENE_MACOS_NOTICE_DIR "${CMAKE_CURRENT_BINARY_DIR}/app-notices")
    file(MAKE_DIRECTORY "${SCENE_MACOS_NOTICE_DIR}")
    configure_file(LICENSE
        "${SCENE_MACOS_NOTICE_DIR}/Project-Apache-2.0.txt" COPYONLY)
    configure_file(NOTICE
        "${SCENE_MACOS_NOTICE_DIR}/Project-NOTICE.txt" COPYONLY)
    configure_file(THIRD_PARTY_NOTICES.md
        "${SCENE_MACOS_NOTICE_DIR}/THIRD_PARTY_NOTICES.md" COPYONLY)
    configure_file(third_party/lz4/LICENSE.BSD-2-Clause
        "${SCENE_MACOS_NOTICE_DIR}/LZ4-BSD-2-Clause.txt" COPYONLY)
    configure_file(third_party/glm/copying.txt
        "${SCENE_MACOS_NOTICE_DIR}/GLM-MIT.txt" COPYONLY)
    configure_file(third_party/nlohmann_json/LICENSE.MIT
        "${SCENE_MACOS_NOTICE_DIR}/nlohmann-json-MIT.txt" COPYONLY)
    configure_file(third_party/stb/LICENSE
        "${SCENE_MACOS_NOTICE_DIR}/stb-MIT-or-Public-Domain.txt" COPYONLY)
    configure_file(third_party/glslang/LICENSE.txt
        "${SCENE_MACOS_NOTICE_DIR}/glslang-LICENSE.txt" COPYONLY)
    configure_file(third_party/spirv-cross/LICENSE
        "${SCENE_MACOS_NOTICE_DIR}/SPIRV-Cross-LICENSE.txt" COPYONLY)
    set(SCENE_MACOS_NOTICE_FILES
        "${SCENE_MACOS_NOTICE_DIR}/Project-Apache-2.0.txt"
        "${SCENE_MACOS_NOTICE_DIR}/Project-NOTICE.txt"
        "${SCENE_MACOS_NOTICE_DIR}/THIRD_PARTY_NOTICES.md"
        "${SCENE_MACOS_NOTICE_DIR}/LZ4-BSD-2-Clause.txt"
        "${SCENE_MACOS_NOTICE_DIR}/GLM-MIT.txt"
        "${SCENE_MACOS_NOTICE_DIR}/nlohmann-json-MIT.txt"
        "${SCENE_MACOS_NOTICE_DIR}/stb-MIT-or-Public-Domain.txt"
        "${SCENE_MACOS_NOTICE_DIR}/glslang-LICENSE.txt"
        "${SCENE_MACOS_NOTICE_DIR}/SPIRV-Cross-LICENSE.txt")
    set_source_files_properties(${SCENE_MACOS_NOTICE_FILES} PROPERTIES
        MACOSX_PACKAGE_LOCATION "Resources/Licenses")
    set_source_files_properties(third_party/stb/stb_vorbis.c PROPERTIES
        COMPILE_OPTIONS "-Wno-tautological-compare")
    add_executable(scene_macos MACOSX_BUNDLE
        ${SCENE_MACOS_NOTICE_FILES}
        src/MacApp/main.mm
        src/MacApp/Bridge/MetalView.mm
        src/MacApp/Bridge/SceneAppController.mm
        src/MacApp/Bridge/SceneRenderOptionsTranslation.cpp
        src/MacApp/Bridge/ScenePreviewSession.mm
        src/MacApp/Wallpaper/SceneWallpaperLoader.mm
        src/MacApp/Wallpaper/WallpaperProjectDescriptor.cpp
        src/MacApp/Wallpaper/VideoWallpaperPlayer.mm
        src/MacApp/Wallpaper/WebWallpaperPlayer.mm
        third_party/stb/stb_vorbis.c
        src/MacApp/UI/AppModelTypes.swift
        src/MacApp/UI/AppModels.swift
        src/MacApp/UI/AppSettingsComponents.swift
        src/MacApp/UI/AppSettingsStore.swift
        src/MacApp/UI/PropertyCondition.swift
        src/MacApp/UI/PrivacyPermissionManager.swift
        src/MacApp/UI/ProjectPropertyOverrideStore.swift
        src/MacApp/UI/ProjectPropertyParser.swift
        src/MacApp/UI/RenderSettingsModel.swift
        src/MacApp/UI/MetalViewRepresentable.swift
        src/MacApp/UI/ContentView.swift
        src/MacApp/UI/WallpaperSettingsView.swift
        src/MacApp/UI/WallpaperLibrary.swift
        src/MacApp/UI/HTMLText.swift
        src/MacApp/UI/AppRootViewProvider.swift
        src/Metal/MetalFXAutoPolicy.cpp
        src/Metal/MetalRenderer.mm
        ${SCENE_RUNTIME_COMMON_SOURCES})
    scene_macos_configure_runtime_target(scene_macos)
    target_include_directories(scene_macos PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/MacApp/Bridge")
    target_compile_options(scene_macos PRIVATE
        $<$<COMPILE_LANGUAGE:Swift>:-target>
        $<$<COMPILE_LANGUAGE:Swift>:${SCENE_MACOS_SWIFT_TARGET}>
        $<$<COMPILE_LANGUAGE:Swift>:-import-objc-header>
        $<$<COMPILE_LANGUAGE:Swift>:${CMAKE_CURRENT_SOURCE_DIR}/src/MacApp/Bridge/SceneApp-Bridging-Header.h>)
    target_link_options(scene_macos PRIVATE -target "${SCENE_MACOS_SWIFT_TARGET}")
    target_link_libraries(scene_macos PRIVATE
        "-framework SwiftUI"
        "-framework CoreServices"
        "-framework WebKit")
    set_target_properties(scene_macos PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/src/MacApp/Info.plist.in"
        MACOSX_BUNDLE_GUI_IDENTIFIER "io.scene-macos.app"
        MACOSX_BUNDLE_BUNDLE_NAME "SceneMacOS"
        MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
        SWIFT_OBJC_BRIDGING_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/src/MacApp/Bridge/SceneApp-Bridging-Header.h"
        SWIFT_MODULE_NAME SceneMacOS
        SWIFT_OBJC_INTERFACE_HEADER_NAME "SceneMacOS-Swift.h"
        XCODE_ATTRIBUTE_SWIFT_OBJC_BRIDGING_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/src/MacApp/Bridge/SceneApp-Bridging-Header.h"
        XCODE_ATTRIBUTE_SWIFT_MODULE_NAME SceneMacOS
        XCODE_ATTRIBUTE_SWIFT_OBJC_INTERFACE_HEADER_NAME "SceneMacOS-Swift.h")
    # Resource-only notice updates must also refresh the bundle signature.
    # Treat the configured license copies as link dependencies so the existing
    # post-build signing step runs after CMake copies them into the bundle.
    set_property(TARGET scene_macos APPEND PROPERTY
        LINK_DEPENDS "${SCENE_MACOS_NOTICE_FILES}")
endif()

if(SCENE_MACOS_ADHOC_SIGN)
    find_program(SCENE_MACOS_CODESIGN codesign REQUIRED)
    set(SCENE_MACOS_ENTITLEMENTS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/MacApp/SceneMacOS.entitlements")
    if(TARGET scene_macos)
        add_custom_command(TARGET scene_macos POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E rm -rf
                "$<TARGET_FILE:scene_macos>.d"
                "$<TARGET_FILE:scene_macos>.dSYM"
                "$<TARGET_FILE:scene_macos>.emit-module.d"
            COMMAND "${CMAKE_COMMAND}" -E rm -f
                "$<TARGET_BUNDLE_DIR:scene_macos>/Contents/Resources/Licenses/Project-MIT.txt"
            COMMAND "${SCENE_MACOS_CODESIGN}" --force --deep --sign -
                --entitlements "${SCENE_MACOS_ENTITLEMENTS}"
                "$<TARGET_BUNDLE_DIR:scene_macos>"
            VERBATIM)
    endif()
endif()
