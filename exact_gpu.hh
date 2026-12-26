// exact_gpu.hh — exact glyph coverage for any affine matrix (T12): the T11
// algorithm on vk_compute, with the same algorithm on the CPU as the fallback.
//
// vk_compute exists ONCE per program (docs/00): the host creates it (or imports
// its own VkDevice with vkc::import_device) and hands the engine a vkc::Device.
// This engine never creates a Vulkan instance or device, and never contains a
// copy of vk_compute. Without a device (or in a build without vk_compute) every
// call still works on the CPU model and `backend()` says so; nothing degrades
// silently. Bytes: CPU model == Sharp byte for byte; GPU within 1/255 of the CPU
// model in a handful of pixels (docs/baseline/exact_proto_T11.txt).
//
// Two ways to receive the result:
//   rasterize()        bytes in host memory (any backend).
//   rasterizeDevice()  GPU backend only: the bytes stay in device memory and the
//                      caller gets a 64-bit device address (a consumer that can
//                      read by address, e.g. a fragment shader with
//                      PhysicalStorageBuffer pointers, needs no readback). vk_compute's
//                      Buffer exposes no VkBuffer, only this address, which is why.
//
// Not thread-safe: one Rasterizer per thread (or serialize calls).
#pragma once

#include "asset_reader.hh"
#include "exact_cov.hh"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vkc { class Device; }

namespace vfe::exact {

struct DeviceCoverage {
  uint64_t address = 0;   // device address of the first byte of the batch's coverage
  size_t bytes = 0;
  struct CellRef { uint32_t offset, stride, w, h; };  // byte offset from `address`; rows `stride` bytes apart
  std::vector<CellRef> cells;
};

class Rasterizer {
 public:
  enum class Backend { Cpu, Gpu };
  struct Stats {
    uint64_t gpuBatches = 0, cpuBatches = 0;
    uint64_t overlapCells = 0;       // T26: cells with overlapping contours redone by the CPU model (it unites them)
    uint64_t overflowFallbacks = 0;  // GPU batches redone on the CPU because the edge list overflowed
    // Wall time spent per phase, summed over calls (ms). plan: counting edges and splitting
    // into batches; upload: building and uploading curves/cells/matrices; gpu: submit and wait;
    // read: downloading and unpacking coverage; cpu: the CPU backend and overflow redo.
    double msPlan = 0, msUpload = 0, msGpu = 0, msRead = 0, msCpu = 0;
    uint64_t cachedCells = 0;     // cells whose curves were already on the GPU (no upload)
    uint64_t uploadedCells = 0;   // cells whose curves were uploaded for this call
    uint64_t cacheFull = 0;       // registerGlyphs() calls refused because the table is full
  };

  Rasterizer();
  ~Rasterizer();
  Rasterizer(const Rasterizer&) = delete;
  Rasterizer& operator=(const Rasterizer&) = delete;

  // Use `device` (owned by the caller, the program's single vk_compute). Reads
  // the compiled kernels (exact_*_vkc.spv) through `assets` under "shaders/".
  // Returns false with `*why` and stays on the CPU when this build has no
  // vk_compute, the device lacks something, or a kernel fails to load.
  bool initGpu(vkc::Device* device, AssetReader& assets, std::string* why = nullptr);

  Backend backend() const;
  bool deviceOutputAvailable() const;  // GPU backend and the device has buffer_device_address
  const Stats& stats() const { return stats_; }

  // T22 curve cache. Uploads each glyph's curves ONCE into a table on the GPU and returns its id
  // (kNoGlyph when the backend is the CPU, or the table is full: `*why` says which, and the cell
  // then simply uploads its curves every call, as before). Put the id in Cell::glyph. The curves
  // are copied; ids live as long as this object. Capacity: kPersistSegs curves in total.
  static constexpr uint32_t kPersistSegs = (1u << 20) - (1u << 18);
  std::vector<uint32_t> registerGlyphs(const std::vector<const std::vector<Seg>*>& glyphs, std::string* why = nullptr);

  // One entry per cell: w*h bytes, rows tightly packed.
  bool rasterize(const std::vector<Cell>& cells, std::vector<std::vector<uint8_t>>& coverage,
                 std::string* why = nullptr);

  // Test hook: scales the edge-count bound the GPU batch is given, to force the
  // overflow fallback (a bound below the real count must give the CPU's bytes).
  void setEdgeBoundScaleForTest(float scale) { boundScale_ = scale; }

  // GPU only, one batch (cells must fit the batch budget): the result stays in
  // device memory until the NEXT call on this object.
  bool rasterizeDevice(const std::vector<Cell>& cells, DeviceCoverage& out, std::string* why = nullptr);

 public:
  struct Gpu;   // implementation detail, public only so the .cc's helpers can name it
 private:
  std::unique_ptr<Gpu> gpu_;
  Stats stats_;
  float boundScale_ = 1.0f;
};

}  // namespace vfe::exact
