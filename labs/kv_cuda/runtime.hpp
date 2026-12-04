#pragma once
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvrtc.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace kv207 {
inline void check(cudaError_t code, const char* what) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(code));
}
inline void check(CUresult code, const char* what) {
    if (code != CUDA_SUCCESS) {
        const char* text = nullptr; cuGetErrorString(code, &text);
        throw std::runtime_error(std::string(what)+": "+(text ? text : "driver error"));
    }
}
inline void check(nvrtcResult code, const char* what) {
    if (code != NVRTC_SUCCESS) throw std::runtime_error(std::string(what)+": "+nvrtcGetErrorString(code));
}
// A destructor cannot report a delayed GPU fault by throwing. Fail visibly rather
// than releasing memory whose completion is unknown and continuing with corruption.
inline void cleanup(cudaError_t code) noexcept {
    if (code != cudaSuccess) { std::fprintf(stderr,"CUDA lifetime failure: %s\n",cudaGetErrorString(code)); std::abort(); }
}
struct DeviceScope {
    int previous = 0;
    explicit DeviceScope(int device) { check(cudaGetDevice(&previous),"get device"); check(cudaSetDevice(device),"set device"); }
    ~DeviceScope() { cleanup(cudaSetDevice(previous)); }
};
struct Buffer {
    void* data = nullptr;
    explicit Buffer(std::size_t bytes = 0) { if (bytes) check(cudaMalloc(&data,bytes),"device allocation"); }
    Buffer(const Buffer&) = delete; Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) cleanup(cudaFree(data)); }
};
struct Event {
    cudaEvent_t value = nullptr;
    Event() { check(cudaEventCreateWithFlags(&value,cudaEventDisableTiming),"event creation"); }
    Event(const Event&) = delete; Event& operator=(const Event&) = delete;
    ~Event() { if (value) cleanup(cudaEventDestroy(value)); }
};
struct Module {
    CUmodule module = nullptr;
    Module(const std::string& file, int device) {
        std::ifstream input(file);
        if (!input) throw std::runtime_error("cannot read CUDA source: "+file);
        const std::string source((std::istreambuf_iterator<char>(input)),{});
        nvrtcProgram program = nullptr;
        check(nvrtcCreateProgram(&program,source.c_str(),"kv.cu",0,nullptr,nullptr),"NVRTC program");
        struct Owner { nvrtcProgram& p; ~Owner() { nvrtcDestroyProgram(&p); } } owner{program};
        cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,device),"device properties");
        const std::string arch = "--gpu-architecture=compute_"+std::to_string(prop.major)+std::to_string(prop.minor);
        const char* options[] = {"--std=c++17",arch.c_str(),"--fmad=false"};
        const auto result = nvrtcCompileProgram(program,3,options);
        if (result != NVRTC_SUCCESS) {
            std::size_t n = 0; check(nvrtcGetProgramLogSize(program,&n),"log size");
            std::string log(n,'\0'); check(nvrtcGetProgramLog(program,log.data()),"compiler log");
            throw std::runtime_error(log);
        }
        std::size_t n = 0; check(nvrtcGetPTXSize(program,&n),"PTX size");
        std::string ptx(n,'\0'); check(nvrtcGetPTX(program,ptx.data()),"PTX");
        check(cuModuleLoadData(&module,ptx.data()),"load module");
    }
    CUfunction function(const char* name) const { CUfunction f; check(cuModuleGetFunction(&f,module,name),name); return f; }
    ~Module() { if (module && cuModuleUnload(module) != CUDA_SUCCESS) std::abort(); }
};
inline void device_pointer(const void* pointer, int device) {
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr,pointer),"pointer attributes");
    if (attr.type != cudaMemoryTypeDevice || attr.device != device)
        throw std::invalid_argument("expected a pointer allocated on the pool CUDA device");
}
}
