# Paged KV

用 C++17 管理请求、页表和完整前缀的共享引用。K/V 张量保存在 CUDA 显存页，GPU 运行分页 Attention 解码。CUDA Events 用于跟踪在途操作和安全回收。

## 构建和测试

使用 Linux 或 WSL、支持 CUDA 的 NVIDIA GPU 和驱动、CUDA Toolkit（含 NVRTC）、CMake 和 GCC。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/paged-kv-demo "$PWD/labs/kv_cuda/device.cu"
```

相关资料：vLLM KVCacheManager / SingleTypeKVCacheManager，参考版本 e7fa26d5。
