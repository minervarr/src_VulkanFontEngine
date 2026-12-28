// exact_vulkan.hh — the few Vulkan objects exact_gpu.cc needs: buffers, compute
// kernels over 8 storage buffers, and one command buffer submitted and waited
// for. Internal to font_exact; not part of the engine's public interface.
#pragma once

#include "exact_gpu.hh"

#include <vulkan/vulkan.h>

#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace vfe::exact::vk {

enum class Memory { Device, Upload, Readback };  // Upload and Readback stay mapped

struct Buffer {
  VkDevice device = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void* mapped = nullptr;
  uint64_t address = 0;
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer();
};

struct Kernel {
  VkDevice device = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  Kernel() = default;
  Kernel(const Kernel&) = delete;
  Kernel& operator=(const Kernel&) = delete;
  ~Kernel();
};

struct Binding {  // the 8 buffers of one dispatch; freed with the Context's pool
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
};

class Context {
 public:
  Context() = default;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  ~Context();

  bool init(const VulkanHost& host, std::string* why);
  bool create(Buffer& out, size_t bytes, Memory memory, bool deviceAddress, const char* name, std::string* why);
  bool create(Kernel& out, const std::vector<uint32_t>& spirv, const char* name, std::string* why);
  bool bind(Binding& out, std::initializer_list<const Buffer*> buffers, std::string* why);
  // Records with `record`, submits and waits. Shader and transfer writes are visible to the host afterwards.
  bool submit(const std::function<void(VkCommandBuffer)>& record, std::string* why);

 private:
  VulkanHost host_{};
  VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkCommandPool commandPool_ = VK_NULL_HANDLE;
  VkCommandBuffer commands_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
};

// Everything written before (shader or transfer) is visible to everything after.
void barrier(VkCommandBuffer cb);
void dispatch(VkCommandBuffer cb, const Kernel& k, const Binding& b, const uint32_t push[4], uint32_t x, uint32_t y);

}  // namespace vfe::exact::vk
