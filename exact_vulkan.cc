// exact_vulkan.cc — see exact_vulkan.hh.
#include "exact_vulkan.hh"

#include "gpu_util.hh"

namespace vfe::exact::vk {

namespace {
constexpr uint32_t kBindings = 8;
constexpr uint32_t kPushBytes = 16;
constexpr uint32_t kMaxSets = 2;  // host output and device output

bool fail(std::string* why, const std::string& what, VkResult r) {
  if (why) *why = what + " failed (VkResult " + std::to_string((int)r) + ")";
  return false;
}
}  // namespace

Buffer::~Buffer() {
  if (buffer) vkDestroyBuffer(device, buffer, nullptr);
  if (memory) vkFreeMemory(device, memory, nullptr);  // unmaps
}

Kernel::~Kernel() {
  if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
}

Context::~Context() {
  if (!host_.device) return;
  if (fence_) vkDestroyFence(host_.device, fence_, nullptr);
  if (commandPool_) vkDestroyCommandPool(host_.device, commandPool_, nullptr);
  if (pool_) vkDestroyDescriptorPool(host_.device, pool_, nullptr);
  if (layout_) vkDestroyPipelineLayout(host_.device, layout_, nullptr);
  if (setLayout_) vkDestroyDescriptorSetLayout(host_.device, setLayout_, nullptr);
}

bool Context::init(const VulkanHost& host, std::string* why) {
  host_ = host;
  VkDescriptorSetLayoutBinding bindings[kBindings] = {};
  for (uint32_t i = 0; i < kBindings; ++i)
    bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sl.bindingCount = kBindings;
  sl.pBindings = bindings;
  VkResult r = vkCreateDescriptorSetLayout(host_.device, &sl, nullptr, &setLayout_);
  if (r != VK_SUCCESS) return fail(why, "vkCreateDescriptorSetLayout", r);

  const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &setLayout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &range;
  r = vkCreatePipelineLayout(host_.device, &pl, nullptr, &layout_);
  if (r != VK_SUCCESS) return fail(why, "vkCreatePipelineLayout", r);

  const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindings * kMaxSets};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kMaxSets;
  dp.poolSizeCount = 1;
  dp.pPoolSizes = &size;
  r = vkCreateDescriptorPool(host_.device, &dp, nullptr, &pool_);
  if (r != VK_SUCCESS) return fail(why, "vkCreateDescriptorPool", r);

  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cp.queueFamilyIndex = host_.queueFamily;
  r = vkCreateCommandPool(host_.device, &cp, nullptr, &commandPool_);
  if (r != VK_SUCCESS) return fail(why, "vkCreateCommandPool", r);

  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ca.commandPool = commandPool_;
  ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ca.commandBufferCount = 1;
  r = vkAllocateCommandBuffers(host_.device, &ca, &commands_);
  if (r != VK_SUCCESS) return fail(why, "vkAllocateCommandBuffers", r);

  const VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  r = vkCreateFence(host_.device, &fc, nullptr, &fence_);
  if (r != VK_SUCCESS) return fail(why, "vkCreateFence", r);
  return true;
}

bool Context::create(Buffer& out, size_t bytes, Memory memory, bool deviceAddress, const char* name, std::string* why) {
  const std::string what = std::string("buffer ") + name;
  out.device = host_.device;
  VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bc.size = bytes;
  bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (deviceAddress) bc.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkResult r = vkCreateBuffer(host_.device, &bc, nullptr, &out.buffer);
  if (r != VK_SUCCESS) return fail(why, what, r);

  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(host_.device, out.buffer, &req);
  constexpr VkMemoryPropertyFlags kMapped = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  if (memory == Memory::Upload) want = kMapped;
  if (memory == Memory::Readback) want = kMapped | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;  // the CPU reads it
  uint32_t type = vfeFindMemoryType(host_.physicalDevice, req.memoryTypeBits, want);
  if (type == UINT32_MAX && memory == Memory::Readback) type = vfeFindMemoryType(host_.physicalDevice, req.memoryTypeBits, kMapped);
  if (type == UINT32_MAX) { if (why) *why = what + ": no suitable memory type"; return false; }

  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  if (deviceAddress) ma.pNext = &flags;
  ma.allocationSize = req.size;
  ma.memoryTypeIndex = type;
  r = vkAllocateMemory(host_.device, &ma, nullptr, &out.memory);
  if (r != VK_SUCCESS) return fail(why, what + ": vkAllocateMemory", r);
  r = vkBindBufferMemory(host_.device, out.buffer, out.memory, 0);
  if (r != VK_SUCCESS) return fail(why, what + ": vkBindBufferMemory", r);
  if (memory != Memory::Device) {
    r = vkMapMemory(host_.device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped);
    if (r != VK_SUCCESS) return fail(why, what + ": vkMapMemory", r);
  }
  if (deviceAddress) {
    // Core in 1.2, an extension before it: fetch whichever the device has.
    auto get = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(host_.device, "vkGetBufferDeviceAddress");
    if (!get) get = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(host_.device, "vkGetBufferDeviceAddressKHR");
    if (!get) { if (why) *why = what + ": the device has no vkGetBufferDeviceAddress"; return false; }
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ai.buffer = out.buffer;
    out.address = get(host_.device, &ai);
  }
  return true;
}

bool Context::create(Kernel& out, const std::vector<uint32_t>& spirv, const char* name, std::string* why) {
  out.device = host_.device;
  VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sm.codeSize = spirv.size() * 4;
  sm.pCode = spirv.data();
  VkShaderModule module = VK_NULL_HANDLE;
  VkResult r = vkCreateShaderModule(host_.device, &sm, nullptr, &module);
  if (r != VK_SUCCESS) return fail(why, std::string(name) + ": vkCreateShaderModule", r);
  VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pc.stage.module = module;
  pc.stage.pName = "main";
  pc.layout = layout_;
  r = vkCreateComputePipelines(host_.device, VK_NULL_HANDLE, 1, &pc, nullptr, &out.pipeline);
  vkDestroyShaderModule(host_.device, module, nullptr);
  if (r != VK_SUCCESS) return fail(why, std::string(name) + ": vkCreateComputePipelines", r);
  return true;
}

bool Context::bind(Binding& out, std::initializer_list<const Buffer*> buffers, std::string* why) {
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &setLayout_;
  VkDescriptorSet set = VK_NULL_HANDLE;
  const VkResult r = vkAllocateDescriptorSets(host_.device, &da, &set);
  if (r != VK_SUCCESS) return fail(why, "vkAllocateDescriptorSets", r);
  VkDescriptorBufferInfo info[kBindings] = {};
  VkWriteDescriptorSet write[kBindings] = {};
  uint32_t i = 0;
  for (const Buffer* b : buffers) {
    info[i] = {b->buffer, 0, VK_WHOLE_SIZE};
    write[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write[i].dstSet = set;
    write[i].dstBinding = i;
    write[i].descriptorCount = 1;
    write[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write[i].pBufferInfo = &info[i];
    ++i;
  }
  vkUpdateDescriptorSets(host_.device, i, write, 0, nullptr);
  out.set = set;
  out.layout = layout_;
  return true;
}

bool Context::submit(const std::function<void(VkCommandBuffer)>& record, std::string* why) {
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkResult r = vkBeginCommandBuffer(commands_, &begin);
  if (r != VK_SUCCESS) return fail(why, "vkBeginCommandBuffer", r);
  record(commands_);
  VkMemoryBarrier toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0, nullptr);
  r = vkEndCommandBuffer(commands_);
  if (r != VK_SUCCESS) return fail(why, "vkEndCommandBuffer", r);
  r = vkResetFences(host_.device, 1, &fence_);
  if (r != VK_SUCCESS) return fail(why, "vkResetFences", r);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &commands_;
  r = vkQueueSubmit(host_.queue, 1, &si, fence_);
  if (r != VK_SUCCESS) return fail(why, "vkQueueSubmit", r);
  r = vkWaitForFences(host_.device, 1, &fence_, VK_TRUE, UINT64_MAX);
  if (r != VK_SUCCESS) return fail(why, "vkWaitForFences", r);
  return true;
}

void barrier(VkCommandBuffer cb) {
  VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  constexpr VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  vkCmdPipelineBarrier(cb, stages, stages, 0, 1, &m, 0, nullptr, 0, nullptr);
}

void dispatch(VkCommandBuffer cb, const Kernel& k, const Binding& b, const uint32_t push[4], uint32_t x, uint32_t y) {
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, b.layout, 0, 1, &b.set, 0, nullptr);
  vkCmdPushConstants(cb, b.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes, push);
  vkCmdDispatch(cb, x, y, 1);
}

}  // namespace vfe::exact::vk
