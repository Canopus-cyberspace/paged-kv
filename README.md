# Paged KV

用 C++17 管理请求、页表和完整前缀的共享引用。K/V 张量保存在 CUDA 显存页，GPU 运行分页 Attention 解码。CUDA Events 用于跟踪在途操作和安全回收。

## 页的生命周期

1. [请求管理器](labs/request_kv_cuda/manager.hpp)用上下文盐值和完整 Token 前缀匹配缓存，先持有命中的页，再申请私有页。申请失败时，临时引用随 RAII 对象释放，已提交的页表保持原状。
2. 写入完成后，整页才会成为可共享的只读前缀。多个请求独立算出相同前缀时，最先完成发布的页继续被复用，未填满的尾页由请求独占。
3. [显存池](labs/kv_cuda/pool.hpp)确认页的引用归零、CUDA Event 已完成后才允许复用。分配成功时返回被淘汰的缓存键，请求层据此删除对应的前缀索引。缓存索引维护从扫描全部前缀，改为每个被淘汰的键一次查找和删除。物理页分配仍扫描页池。
4. [分页解码核](labs/kv_cuda/device.cu)直接按块表读取显存里的 K/V。请求释放与 GPU 完成是独立事件，解码票据继续持有流上的页表资源。

当前实现的请求管理器由宿主串行调用，写入完成后同步发布。前缀键保存完整 Token 历史，便于核对上下文匹配，也有额外的宿主内存开销。

## 构建和测试

使用 Linux 或 WSL、支持 CUDA 的 NVIDIA GPU 和驱动、CUDA Toolkit（含 NVRTC）、CMake 和 GCC。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/paged-kv-demo "$PWD/labs/kv_cuda/device.cu"
```

回归覆盖容量拒绝、缓存键隔离、跨流页复用和独立高精度输出。另一个测试让 32 个不同上下文轮流使用同一个 3 页显存池，逐次校验解码结果，同时检查完整前缀索引的峰值和最终值均为 2。

RTX 4060 Laptop GPU、CUDA 12.4 环境下，26 组回归全部通过。1,161 个解码输出与高精度参考对照，最大绝对误差约 `1.38e-7`。

相关资料：vLLM KVCacheManager / SingleTypeKVCacheManager，参考版本 e7fa26d5。
