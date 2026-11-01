// The Windows reader: DXGI's per-process video memory accounting (IDXGIAdapter3::QueryVideoMemoryInfo), the same ledger the counters behind Task Manager's
// per-process GPU columns come from. No device is created and nothing is allocated on the card: the factory and the adapter are only asked.
#include <windows.h>

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <string>
#include <utility>

#include "zethus/core/ipc/os_gpu_memory.hpp"

namespace zethus::ipc {

namespace {

using Microsoft::WRL::ComPtr;

std::string utf8_of(const wchar_t* text) {
  if (text == nullptr || *text == L'\0') return {};
  const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
  if (size <= 1) return {};
  std::string out(static_cast<std::size_t>(size - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr);
  return out;
}

class DxgiReader final : public OsGpuMemoryReader {
 public:
  DxgiReader(ComPtr<IDXGIAdapter3> adapter, std::string name) : adapter_(std::move(adapter)), name_(std::move(name)) {}

  std::string adapter() const override { return name_; }

  std::optional<OsGpuMemory> read() override {
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    DXGI_QUERY_VIDEO_MEMORY_INFO shared{};
    if (FAILED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local))) return std::nullopt;
    if (FAILED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared))) return std::nullopt;
    return os_gpu_memory_from_bytes(local.CurrentUsage, local.Budget, shared.CurrentUsage);
  }

 private:
  ComPtr<IDXGIAdapter3> adapter_;
  std::string name_;
};

}  // namespace

std::unique_ptr<OsGpuMemoryReader> OsGpuMemoryReader::open() {
  ComPtr<IDXGIFactory1> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nullptr;

  // Of the hardware adapters, the one with the most dedicated memory: on a machine with an integrated GPU beside the card, the card.
  ComPtr<IDXGIAdapter1> best;
  DXGI_ADAPTER_DESC1 best_desc{};
  for (UINT index = 0;; ++index) {
    ComPtr<IDXGIAdapter1> candidate;
    if (factory->EnumAdapters1(index, &candidate) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(candidate->GetDesc1(&desc))) continue;
    if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;
    if (best == nullptr || desc.DedicatedVideoMemory > best_desc.DedicatedVideoMemory) {
      best = candidate;
      best_desc = desc;
    }
  }
  if (best == nullptr) return nullptr;

  ComPtr<IDXGIAdapter3> adapter;
  if (FAILED(best.As(&adapter))) return nullptr;
  auto reader = std::make_unique<DxgiReader>(std::move(adapter), utf8_of(best_desc.Description));
  if (!reader->read()) return nullptr;  // an adapter that does not answer is no reader
  return reader;
}

}  // namespace zethus::ipc
