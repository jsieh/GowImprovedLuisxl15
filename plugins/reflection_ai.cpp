#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <pthread.h>
#include <string>
#include <vector>

#include "render_hook.h"
#include "onnxruntime_c_api.h"
#include "shaderc/shaderc.h"

#define EXPORT __attribute__((visibility("default")))

#define VK_DEVICE_FUNCTIONS(X)                         \
    X(CreateBuffer)                                    \
    X(DestroyBuffer)                                   \
    X(GetBufferMemoryRequirements)                     \
    X(AllocateMemory)                                  \
    X(FreeMemory)                                      \
    X(BindBufferMemory)                                \
    X(MapMemory)                                       \
    X(UnmapMemory)                                     \
    X(CreateImage)                                     \
    X(DestroyImage)                                    \
    X(GetImageMemoryRequirements)                      \
    X(BindImageMemory)                                 \
    X(CreateImageView)                                 \
    X(DestroyImageView)                                \
    X(CreateSampler)                                   \
    X(DestroySampler)                                  \
    X(CreateDescriptorSetLayout)                       \
    X(DestroyDescriptorSetLayout)                      \
    X(CreateDescriptorPool)                            \
    X(DestroyDescriptorPool)                           \
    X(AllocateDescriptorSets)                          \
    X(UpdateDescriptorSets)                            \
    X(CreatePipelineLayout)                            \
    X(DestroyPipelineLayout)                           \
    X(CreateShaderModule)                              \
    X(DestroyShaderModule)                             \
    X(CreateComputePipelines)                          \
    X(DestroyPipeline)                                 \
    X(CmdPipelineBarrier)                              \
    X(CmdCopyImageToBuffer)                            \
    X(CmdCopyBufferToImage)                            \
    X(CmdBindPipeline)                                 \
    X(CmdBindDescriptorSets)                           \
    X(CmdPushConstants)                                \
    X(CmdDispatch)                                     \
    X(DeviceWaitIdle)

#define DECLARE_VK(name) static PFN_vk##name p_##name;
VK_DEVICE_FUNCTIONS(DECLARE_VK)
#undef DECLARE_VK

static const VtRhHost *g_host;
static PFN_vkGetPhysicalDeviceMemoryProperties p_GetPhysicalDeviceMemoryProperties;

static VkImage g_mask_image;
static VkImageView g_mask_view;
static VkDeviceMemory g_mask_memory;
static VkBuffer g_mask_upload_buffer;
static VkDeviceMemory g_mask_upload_memory;
static uint8_t *g_mask_upload = nullptr;
static bool g_mask_layout_initialized = false;
static bool g_mask_upload_pending = false;

static VkImage g_output_image;
static VkImageView g_output_view;
static VkDeviceMemory g_output_memory;
static uint32_t g_output_width;
static uint32_t g_output_height;
static bool g_output_layout_initialized = false;

static VkBuffer g_readback_buffer;
static VkDeviceMemory g_readback_memory;
static uint8_t *g_readback = nullptr;
static VkDeviceSize g_readback_size;
static bool g_readback_pending = false;

static VkSampler g_scene_sampler;
static VkSampler g_mask_sampler;
static VkDescriptorSetLayout g_descriptor_layout;
static VkDescriptorPool g_descriptor_pool;
static VkDescriptorSet g_descriptor_set;
static VkPipelineLayout g_pipeline_layout;
static VkPipeline g_pipeline;

static float g_horizon = 0.52f;
static float g_strength = 0.7f;
static bool g_format_warned = false;
static bool g_vk_ready = false;

static void *g_ort_library;
static const OrtApi *g_ort;
static OrtEnv *g_ort_env;
static OrtSession *g_ort_session;
static OrtMemoryInfo *g_ort_memory;

static pthread_mutex_t g_worker_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_worker_condition = PTHREAD_COND_INITIALIZER;
static pthread_t g_worker;
static bool g_worker_started;
static bool g_worker_stopping;
static bool g_worker_busy;
static bool g_worker_pending;
static bool g_result_pending;
static std::vector<uint8_t> g_pending_pixels;
static uint32_t g_pending_width;
static uint32_t g_pending_height;
static uint8_t g_result_mask[128 * 128];

static void log_line(const char *message) {
    if (g_host && g_host->log) g_host->log(message);
}

static bool ort_status(OrtStatus *status, const char *operation) {
    if (!status) return true;
    char line[384];
    std::snprintf(line, sizeof line, "ADE20K: %s failed: %s", operation, g_ort->GetErrorMessage(status));
    log_line(line);
    g_ort->ReleaseStatus(status);
    return false;
}

static bool ort_init() {
    const char *dll_dir = std::getenv("VITART_DLL_DIR");
    if (!dll_dir || !*dll_dir) {
        log_line("ADE20K: VITART_DLL_DIR is not set");
        return false;
    }
    const std::string library_path = std::string(dll_dir) + "/libonnxruntime.so";
    g_ort_library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_ort_library) {
        char line[384];
        std::snprintf(line, sizeof line, "ADE20K: could not load %s: %s", library_path.c_str(), dlerror());
        log_line(line);
        return false;
    }
    using GetApiBase = const OrtApiBase *(*)();
    GetApiBase get_api_base = reinterpret_cast<GetApiBase>(dlsym(g_ort_library, "OrtGetApiBase"));
    if (!get_api_base) {
        log_line("ADE20K: libonnxruntime.so does not export OrtGetApiBase");
        return false;
    }
    const OrtApiBase *api_base = get_api_base();
    g_ort = api_base ? api_base->GetApi(ORT_API_VERSION) : nullptr;
    if (!g_ort) {
        log_line("ADE20K: ONNX Runtime API version mismatch");
        return false;
    }

    const std::string model_path = std::string(g_host->data_dir) + "/dll/model.onnx";
    if (!ort_status(g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "gow-ade20k", &g_ort_env), "CreateEnv"))
        return false;
    OrtSessionOptions *options = nullptr;
    if (!ort_status(g_ort->CreateSessionOptions(&options), "CreateSessionOptions")) return false;
    bool ok = ort_status(g_ort->SetIntraOpNumThreads(options, 2), "SetIntraOpNumThreads") &&
              ort_status(g_ort->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "SetGraphOptimizationLevel") &&
              ort_status(g_ort->CreateSession(g_ort_env, model_path.c_str(), options, &g_ort_session), "CreateSession");
    g_ort->ReleaseSessionOptions(options);
    if (!ok) return false;
    return ort_status(g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_ort_memory),
                      "CreateCpuMemoryInfo");
}

static void ort_shutdown() {
    if (g_ort) {
        if (g_ort_memory) g_ort->ReleaseMemoryInfo(g_ort_memory);
        if (g_ort_session) g_ort->ReleaseSession(g_ort_session);
        if (g_ort_env) g_ort->ReleaseEnv(g_ort_env);
    }
    g_ort_memory = nullptr;
    g_ort_session = nullptr;
    g_ort_env = nullptr;
    g_ort = nullptr;
    if (g_ort_library) dlclose(g_ort_library);
    g_ort_library = nullptr;
}

static void preprocess(const std::vector<uint8_t> &rgba, uint32_t width, uint32_t height,
                       std::vector<float> &tensor) {
    constexpr uint32_t side = 512;
    constexpr float means[3] = {0.485f, 0.456f, 0.406f};
    constexpr float stddevs[3] = {0.229f, 0.224f, 0.225f};
    tensor.resize(3u * side * side);
    for (uint32_t y = 0; y < side; ++y) {
        const float fy = std::max(0.0f, std::min(static_cast<float>(height - 1),
                                                 (static_cast<float>(y) + 0.5f) * height / side - 0.5f));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, static_cast<int>(height) - 1);
        const float wy = fy - std::floor(fy);
        for (uint32_t x = 0; x < side; ++x) {
            const float fx = std::max(0.0f, std::min(static_cast<float>(width - 1),
                                                     (static_cast<float>(x) + 0.5f) * width / side - 0.5f));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, static_cast<int>(width) - 1);
            const float wx = fx - std::floor(fx);
            const size_t p00 = (static_cast<size_t>(y0) * width + x0) * 4;
            const size_t p10 = (static_cast<size_t>(y0) * width + x1) * 4;
            const size_t p01 = (static_cast<size_t>(y1) * width + x0) * 4;
            const size_t p11 = (static_cast<size_t>(y1) * width + x1) * 4;
            const size_t dst = static_cast<size_t>(y) * side + x;
            for (size_t c = 0; c < 3; ++c) {
                const float a = rgba[p00 + c] * (1.0f - wx) + rgba[p10 + c] * wx;
                const float b = rgba[p01 + c] * (1.0f - wx) + rgba[p11 + c] * wx;
                const float value = (a * (1.0f - wy) + b * wy) / 255.0f;
                tensor[c * side * side + dst] = (value - means[c]) / stddevs[c];
            }
        }
    }
}

static bool infer_floor(const std::vector<uint8_t> &pixels, uint32_t width, uint32_t height,
                        uint8_t mask[128 * 128]) {
    if (!g_ort || !g_ort_session || width == 0 || height == 0) return false;
    std::vector<float> input;
    preprocess(pixels, width, height, input);
    const int64_t input_shape[4] = {1, 3, 512, 512};
    OrtValue *input_value = nullptr;
    if (!ort_status(g_ort->CreateTensorWithDataAsOrtValue(
                        g_ort_memory, input.data(), input.size() * sizeof(float), input_shape, 4,
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_value),
                    "CreateTensor")) return false;
    const char *input_names[] = {"pixel_values"};
    const char *output_names[] = {"logits"};
    const OrtValue *input_values[] = {input_value};
    OrtValue *output_value = nullptr;
    OrtStatus *run_status = g_ort->Run(g_ort_session, nullptr, input_names,
                                       input_values, 1,
                                       output_names, 1, &output_value);
    g_ort->ReleaseValue(input_value);
    if (!ort_status(run_status, "Run")) return false;

    OrtTensorTypeAndShapeInfo *shape_info = nullptr;
    bool ok = ort_status(g_ort->GetTensorTypeAndShape(output_value, &shape_info), "GetTensorTypeAndShape");
    size_t rank = 0;
    int64_t shape[4] = {};
    if (ok) ok = ort_status(g_ort->GetDimensionsCount(shape_info, &rank), "GetDimensionsCount") &&
                 rank == 4 && ort_status(g_ort->GetDimensions(shape_info, shape, 4), "GetDimensions");
    size_t element_count = 0;
    if (ok) ok = ort_status(g_ort->GetTensorShapeElementCount(shape_info, &element_count), "GetTensorShapeElementCount");
    float *logits = nullptr;
    if (ok) ok = ort_status(g_ort->GetTensorMutableData(output_value, reinterpret_cast<void **>(&logits)),
                            "GetTensorMutableData");
    if (shape_info) g_ort->ReleaseTensorTypeAndShapeInfo(shape_info);
    if (!ok || !logits || shape[0] != 1 || shape[1] != 150 || shape[2] <= 0 || shape[3] <= 0 ||
        element_count != static_cast<size_t>(shape[1] * shape[2] * shape[3])) {
        g_ort->ReleaseValue(output_value);
        log_line("ADE20K: unexpected model output; expected [1,150,H,W]");
        return false;
    }

    const size_t plane = static_cast<size_t>(shape[2] * shape[3]);
    for (size_t y = 0; y < 128; ++y) {
        const size_t sy = std::min(static_cast<size_t>(shape[2] - 1), y * static_cast<size_t>(shape[2]) / 128);
        for (size_t x = 0; x < 128; ++x) {
            const size_t sx = std::min(static_cast<size_t>(shape[3] - 1), x * static_cast<size_t>(shape[3]) / 128);
            const size_t pos = sy * static_cast<size_t>(shape[3]) + sx;
            float max_logit = -INFINITY;
            int best_class = -1;
            for (int c = 0; c < 150; ++c) {
                const float v = logits[static_cast<size_t>(c) * plane + pos];
                if (v > max_logit) max_logit = v, best_class = c;
            }
            float denom = 0.0f;
            for (int c = 0; c < 150; ++c)
                denom += std::exp(logits[static_cast<size_t>(c) * plane + pos] - max_logit);
            const float confidence = best_class == 3
                                         ? std::exp(logits[3u * plane + pos] - max_logit) / std::max(denom, 1e-20f)
                                         : 0.0f;
            mask[y * 128 + x] = static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, confidence)) * 255.0f);
        }
    }
    g_ort->ReleaseValue(output_value);
    return true;
}

static void *worker_main(void *) {
    for (;;) {
        pthread_mutex_lock(&g_worker_mutex);
        while (!g_worker_pending && !g_worker_stopping) pthread_cond_wait(&g_worker_condition, &g_worker_mutex);
        if (g_worker_stopping) {
            pthread_mutex_unlock(&g_worker_mutex);
            return nullptr;
        }
        std::vector<uint8_t> pixels;
        pixels.swap(g_pending_pixels);
        const uint32_t width = g_pending_width, height = g_pending_height;
        g_worker_pending = false;
        pthread_mutex_unlock(&g_worker_mutex);

        uint8_t result[128 * 128];
        const bool ok = infer_floor(pixels, width, height, result);
        pthread_mutex_lock(&g_worker_mutex);
        if (ok) {
            std::memcpy(g_result_mask, result, sizeof result);
            g_result_pending = true;
        }
        g_worker_busy = false;
        pthread_mutex_unlock(&g_worker_mutex);
    }
}

static void queue_inference(const uint8_t *pixels, uint32_t width, uint32_t height) {
    pthread_mutex_lock(&g_worker_mutex);
    if (!g_worker_busy && !g_worker_stopping) {
        g_pending_pixels.assign(pixels, pixels + static_cast<size_t>(width) * height * 4);
        g_pending_width = width;
        g_pending_height = height;
        g_worker_busy = true;
        g_worker_pending = true;
        pthread_cond_signal(&g_worker_condition);
    }
    pthread_mutex_unlock(&g_worker_mutex);
}

static int find_memory_type(uint32_t bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) {
    VkPhysicalDeviceMemoryProperties props{};
    p_GetPhysicalDeviceMemoryProperties(g_host->physical_device, &props);
    int fallback = -1;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(bits & (1u << i)) || (props.memoryTypes[i].propertyFlags & required) != required) continue;
        if ((props.memoryTypes[i].propertyFlags & preferred) == preferred) return static_cast<int>(i);
        if (fallback < 0) fallback = static_cast<int>(i);
    }
    return fallback;
}

static bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *buffer,
                          VkDeviceMemory *memory, uint8_t **mapped) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (p_CreateBuffer(g_host->device, &info, nullptr, buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_GetBufferMemoryRequirements(g_host->device, *buffer, &req);
    const int type = find_memory_type(req.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (type < 0) return false;
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = static_cast<uint32_t>(type);
    if (p_AllocateMemory(g_host->device, &alloc, nullptr, memory) != VK_SUCCESS ||
        p_BindBufferMemory(g_host->device, *buffer, *memory, 0) != VK_SUCCESS) return false;
    return !mapped || p_MapMemory(g_host->device, *memory, 0, VK_WHOLE_SIZE, 0,
                                  reinterpret_cast<void **>(mapped)) == VK_SUCCESS;
}

static bool create_image(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                         VkImage *image, VkDeviceMemory *memory, VkImageView *view) {
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {width, height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (p_CreateImage(g_host->device, &ci, nullptr, image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_GetImageMemoryRequirements(g_host->device, *image, &req);
    int type = find_memory_type(req.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0) return false;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = static_cast<uint32_t>(type);
    if (p_AllocateMemory(g_host->device, &ai, nullptr, memory) != VK_SUCCESS ||
        p_BindImageMemory(g_host->device, *image, *memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = *image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = vi.subresourceRange.layerCount = 1;
    return p_CreateImageView(g_host->device, &vi, nullptr, view) == VK_SUCCESS;
}

static void destroy_buffer(VkBuffer &buffer, VkDeviceMemory &memory, uint8_t *&mapped) {
    if (mapped && memory) p_UnmapMemory(g_host->device, memory);
    if (buffer) p_DestroyBuffer(g_host->device, buffer, nullptr);
    if (memory) p_FreeMemory(g_host->device, memory, nullptr);
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
    mapped = nullptr;
}

static void destroy_output() {
    if (g_output_view) p_DestroyImageView(g_host->device, g_output_view, nullptr);
    if (g_output_image) p_DestroyImage(g_host->device, g_output_image, nullptr);
    if (g_output_memory) p_FreeMemory(g_host->device, g_output_memory, nullptr);
    g_output_image = VK_NULL_HANDLE;
    g_output_view = VK_NULL_HANDLE;
    g_output_memory = VK_NULL_HANDLE;
    g_output_width = g_output_height = 0;
    g_output_layout_initialized = false;
    destroy_buffer(g_readback_buffer, g_readback_memory, g_readback);
    g_readback_size = 0;
    g_readback_pending = false;
}

static bool create_gpu_pipeline() {
    VkDescriptorSetLayoutBinding bindings[3]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dl{};
    dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dl.bindingCount = 3;
    dl.pBindings = bindings;
    if (p_CreateDescriptorSetLayout(g_host->device, &dl, nullptr, &g_descriptor_layout) != VK_SUCCESS) return false;

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
    VkDescriptorPoolCreateInfo dp{};
    dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp.maxSets = 1;
    dp.poolSizeCount = 2;
    dp.pPoolSizes = pool_sizes;
    if (p_CreateDescriptorPool(g_host->device, &dp, nullptr, &g_descriptor_pool) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds.descriptorPool = g_descriptor_pool;
    ds.descriptorSetCount = 1;
    ds.pSetLayouts = &g_descriptor_layout;
    if (p_AllocateDescriptorSets(g_host->device, &ds, &g_descriptor_set) != VK_SUCCESS) return false;

    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.0f;
    if (p_CreateSampler(g_host->device, &si, nullptr, &g_scene_sampler) != VK_SUCCESS) return false;
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    if (p_CreateSampler(g_host->device, &si, nullptr, &g_mask_sampler) != VK_SUCCESS) return false;

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.size = sizeof(float) * 2;
    VkPipelineLayoutCreateInfo pl{};
    pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &g_descriptor_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    if (p_CreatePipelineLayout(g_host->device, &pl, nullptr, &g_pipeline_layout) != VK_SUCCESS) return false;

    const std::string path = std::string(g_host->data_dir) + "/dll/reflection_ai.comp";
    std::ifstream input(path);
    if (!input) {
        log_line("ADE20K: reflection_ai.comp is missing from data/dll");
        return false;
    }
    const std::string shader_source((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    if (!compiler || !options) {
        if (options) shaderc_compile_options_release(options);
        if (compiler) shaderc_compiler_release(compiler);
        return false;
    }
    shaderc_compile_options_set_source_language(options, shaderc_source_language_glsl);
    shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_1);
    shaderc_compile_options_set_optimization_level(options, shaderc_optimization_level_performance);
    shaderc_compilation_result_t compiled = shaderc_compile_into_spv(
        compiler, shader_source.data(), shader_source.size(), shaderc_compute_shader,
        "reflection_ai.comp", "main", options);
    shaderc_compile_options_release(options);
    shaderc_compiler_release(compiler);
    if (!compiled || shaderc_result_get_compilation_status(compiled) != shaderc_compilation_status_success) {
        if (compiled) {
            char line[512];
            std::snprintf(line, sizeof line, "ADE20K: shader compile failed: %.440s",
                          shaderc_result_get_error_message(compiled));
            log_line(line);
            shaderc_result_release(compiled);
        }
        return false;
    }
    VkShaderModuleCreateInfo sm{};
    sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm.codeSize = shaderc_result_get_length(compiled);
    sm.pCode = reinterpret_cast<const uint32_t *>(shaderc_result_get_bytes(compiled));
    VkShaderModule module = VK_NULL_HANDLE;
    if (p_CreateShaderModule(g_host->device, &sm, nullptr, &module) != VK_SUCCESS) {
        shaderc_result_release(compiled);
        return false;
    }
    VkComputePipelineCreateInfo cp{};
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = module;
    cp.stage.pName = "main";
    cp.layout = g_pipeline_layout;
    const VkResult result = p_CreateComputePipelines(g_host->device, VK_NULL_HANDLE, 1, &cp, nullptr, &g_pipeline);
    p_DestroyShaderModule(g_host->device, module, nullptr);
    shaderc_result_release(compiled);
    return result == VK_SUCCESS;
}

static bool create_fixed_resources() {
    if (!create_image(128, 128, VK_FORMAT_R8_UNORM,
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                      &g_mask_image, &g_mask_memory, &g_mask_view))
        return false;
    if (!create_buffer(128u * 128u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       &g_mask_upload_buffer, &g_mask_upload_memory, &g_mask_upload))
        return false;
    std::memset(g_mask_upload, 0, 128u * 128u);
    return true;
}

static bool ensure_frame_resources(uint32_t width, uint32_t height) {
    if (g_output_image && g_output_view && g_readback_buffer && g_readback &&
        width == g_output_width && height == g_output_height)
        return true;
    if (g_output_image || g_output_view || g_output_memory || g_readback_buffer || g_readback_memory) {
        if (p_DeviceWaitIdle(g_host->device) != VK_SUCCESS) return false;
        destroy_output();
    }
    const VkImageUsageFlags out_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!create_image(width, height, VK_FORMAT_R8G8B8A8_UNORM, out_usage,
                      &g_output_image, &g_output_memory, &g_output_view)) {
        destroy_output();
        return false;
    }
    const VkDeviceSize size = static_cast<VkDeviceSize>(width) * height * 4;
    if (size / 4 / width != height ||
        !create_buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &g_readback_buffer,
                       &g_readback_memory, &g_readback)) {
        destroy_output();
        return false;
    }
    g_readback_size = size;
    g_output_width = width;
    g_output_height = height;
    return true;
}

static void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                          VkImageLayout new_layout, VkAccessFlags src_access,
                          VkAccessFlags dst_access, VkPipelineStageFlags src_stage,
                          VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.levelCount = barrier.subresourceRange.layerCount = 1;
    p_CmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

static void consume_readback(uint64_t frame_index) {
    if (!g_readback_pending || !g_readback) return;
    g_readback_pending = false;
    if (frame_index % 8 != 1) return;
    std::vector<uint8_t> pixels(g_readback, g_readback + g_readback_size);
    queue_inference(pixels.data(), g_output_width, g_output_height);
}

static bool refresh_mask(VkCommandBuffer cmd) {
    pthread_mutex_lock(&g_worker_mutex);
    if (g_result_pending) {
        std::memcpy(g_mask_upload, g_result_mask, sizeof g_result_mask);
        g_result_pending = false;
        g_mask_upload_pending = true;
    }
    pthread_mutex_unlock(&g_worker_mutex);

    if (!g_mask_layout_initialized) {
        image_barrier(cmd, g_mask_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT);
        g_mask_upload_pending = true;
    } else if (g_mask_upload_pending) {
        image_barrier(cmd, g_mask_image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                      VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    if (g_mask_upload_pending) {
        VkBufferMemoryBarrier buffer_barrier{};
        buffer_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        buffer_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        buffer_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        buffer_barrier.srcQueueFamilyIndex = buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        buffer_barrier.buffer = g_mask_upload_buffer;
        buffer_barrier.size = VK_WHOLE_SIZE;
        p_CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 1, &buffer_barrier, 0, nullptr);
        VkBufferImageCopy copy{};
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy.imageSubresource.layerCount = 1;
        copy.imageExtent = {128, 128, 1};
        p_CmdCopyBufferToImage(cmd, g_mask_upload_buffer, g_mask_image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        image_barrier(cmd, g_mask_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        g_mask_layout_initialized = true;
        g_mask_upload_pending = false;
    }
    return true;
}

static void update_descriptors(VkImageView scene_view) {
    VkDescriptorImageInfo images[3]{};
    images[0] = {g_scene_sampler, scene_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    images[1] = {g_mask_sampler, g_mask_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    images[2] = {VK_NULL_HANDLE, g_output_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = g_descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE :
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &images[i];
    }
    p_UpdateDescriptorSets(g_host->device, 3, writes, 0, nullptr);
}

static void capture_frame(VtRhFrame *frame) {
    if ((frame->flags & VT_RH_FRAME_REPEAT) || frame->index % 8 != 0 ||
        frame->format != VK_FORMAT_R8G8B8A8_UNORM ||
        !(frame->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        if (!g_format_warned && (frame->format != VK_FORMAT_R8G8B8A8_UNORM ||
                                 !(frame->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))) {
            g_format_warned = true;
            log_line("ADE20K: input must be R8G8B8A8_UNORM with TRANSFER_SRC usage; AI mask disabled");
        }
        return;
    }
    VkBufferMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_HOST_READ_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    before.srcQueueFamilyIndex = before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    before.buffer = g_readback_buffer;
    before.size = g_readback_size;
    p_CmdPipelineBarrier(frame->cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 1, &before, 0, nullptr);
    image_barrier(frame->cmd, frame->image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                  VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource.layerCount = 1;
    copy.imageExtent = {frame->width, frame->height, 1};
    p_CmdCopyImageToBuffer(frame->cmd, frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           g_readback_buffer, 1, &copy);
    image_barrier(frame->cmd, frame->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    VkBufferMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    after.srcQueueFamilyIndex = after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    after.buffer = g_readback_buffer;
    after.size = g_readback_size;
    p_CmdPipelineBarrier(frame->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 0, nullptr, 1, &after, 0, nullptr);
    g_readback_pending = true;
}

static void plugin_shutdown();

static int plugin_init(const VtRhHost *host) {
    g_host = host;
    if (host->abi != VT_RH_ABI || !ort_init()) {
        ort_shutdown();
        g_host = nullptr;
        return 1;
    }

#define LOAD_VK(name)                                                                    \
    p_##name = reinterpret_cast<PFN_vk##name>(host->get_device_proc_addr(host->device, "vk" #name)); \
    if (!p_##name) {                                                                     \
        ort_shutdown();                                                                  \
        g_host = nullptr;                                                                \
        return 2;                                                                        \
    }
    VK_DEVICE_FUNCTIONS(LOAD_VK)
#undef LOAD_VK
    g_vk_ready = true;
    p_GetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        host->get_instance_proc_addr(host->instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (!p_GetPhysicalDeviceMemoryProperties || !create_gpu_pipeline() || !create_fixed_resources()) {
        plugin_shutdown();
        return 3;
    }

    char value[32];
    host->ini_get("ai_reflection_horizon", "0.52", value, sizeof value);
    g_horizon = std::max(0.1f, std::min(0.9f, std::strtof(value, nullptr)));
    host->ini_get("ai_reflection_strength", "0.70", value, sizeof value);
    g_strength = std::max(0.0f, std::min(1.0f, std::strtof(value, nullptr)));
    g_worker_stopping = false;
    if (pthread_create(&g_worker, nullptr, worker_main, nullptr) != 0) {
        plugin_shutdown();
        return 4;
    }
    g_worker_started = true;
    log_line("ADE20K reflection plugin ready (SegFormer floor class 3, inference every 8 frames)");
    return 0;
}

static void plugin_on_scene(VtRhFrame *frame) {
    if (!frame || frame->format != VK_FORMAT_R8G8B8A8_UNORM || !frame->view ||
        frame->width == 0 || frame->height == 0)
        return;
    consume_readback(frame->index);
    if (!ensure_frame_resources(frame->width, frame->height)) return;
    if (!refresh_mask(frame->cmd)) return;
    update_descriptors(frame->view);

    if (!g_output_layout_initialized) {
        image_barrier(frame->cmd, g_output_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                      0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        g_output_layout_initialized = true;
    } else {
        image_barrier(frame->cmd, g_output_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                      VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    p_CmdBindPipeline(frame->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    p_CmdBindDescriptorSets(frame->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline_layout,
                            0, 1, &g_descriptor_set, 0, nullptr);
    const float params[2] = {g_horizon, g_strength};
    p_CmdPushConstants(frame->cmd, g_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof params, params);
    p_CmdDispatch(frame->cmd, (frame->width + 7) / 8, (frame->height + 7) / 8, 1);
    capture_frame(frame);

    frame->out_image = g_output_image;
    frame->out_view = g_output_view;
    frame->out_format = VK_FORMAT_R8G8B8A8_UNORM;
    frame->out_width = frame->width;
    frame->out_height = frame->height;
}

static void plugin_shutdown() {
    if (g_worker_started) {
        pthread_mutex_lock(&g_worker_mutex);
        g_worker_stopping = true;
        pthread_cond_signal(&g_worker_condition);
        pthread_mutex_unlock(&g_worker_mutex);
        pthread_join(g_worker, nullptr);
        g_worker_started = false;
    }
    if (g_vk_ready && g_host && g_host->device) p_DeviceWaitIdle(g_host->device);
    if (!g_vk_ready) {
        ort_shutdown();
        g_host = nullptr;
        return;
    }
    if (g_pipeline) p_DestroyPipeline(g_host->device, g_pipeline, nullptr);
    if (g_pipeline_layout) p_DestroyPipelineLayout(g_host->device, g_pipeline_layout, nullptr);
    if (g_descriptor_pool) p_DestroyDescriptorPool(g_host->device, g_descriptor_pool, nullptr);
    if (g_descriptor_layout) p_DestroyDescriptorSetLayout(g_host->device, g_descriptor_layout, nullptr);
    if (g_scene_sampler) p_DestroySampler(g_host->device, g_scene_sampler, nullptr);
    if (g_mask_sampler) p_DestroySampler(g_host->device, g_mask_sampler, nullptr);
    destroy_output();
    destroy_buffer(g_mask_upload_buffer, g_mask_upload_memory, g_mask_upload);
    if (g_mask_view) p_DestroyImageView(g_host->device, g_mask_view, nullptr);
    if (g_mask_image) p_DestroyImage(g_host->device, g_mask_image, nullptr);
    if (g_mask_memory) p_FreeMemory(g_host->device, g_mask_memory, nullptr);
    g_mask_view = VK_NULL_HANDLE;
    g_mask_image = VK_NULL_HANDLE;
    g_mask_memory = VK_NULL_HANDLE;
    ort_shutdown();
    g_descriptor_pool = VK_NULL_HANDLE;
    g_pipeline = VK_NULL_HANDLE;
    g_vk_ready = false;
    g_host = nullptr;
}

static const VtRhPlugin g_plugin = {
    VT_RH_ABI, sizeof(VtRhPlugin), "reflection_ai", plugin_init, plugin_shutdown, plugin_on_scene, nullptr,
};

extern "C" EXPORT const VtRhPlugin *vt_renderhook_entry(const VtRhHost *host) {
    return host && host->abi == VT_RH_ABI ? &g_plugin : nullptr;
}
