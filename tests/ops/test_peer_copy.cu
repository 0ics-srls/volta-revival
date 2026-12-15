// Copies between two GPUs of one process, the transport an expert bank on a peer card would use: whether the
// pair has peer access, that cudaMemcpyPeerAsync issued from the destination's thread on a destination stream
// delivers the bytes, and how fast it is in expert-sized pieces and in one piece, beside a pinned host-to-device
// copy of the same size. Device 0 is the destination (the primary), device 1 the source (the peer). With fewer
// than two devices it has nothing to test (exit 77).

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAILED: %s\n", what.c_str());
    }
}

void require(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string name_of(int device) {
    cudaDeviceProp p{};
    require(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
    return p.name;
}

} // namespace

int main() {
    int devices = 0;
    require(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices < 2) {
        std::printf("one device: nothing to copy between\n");
        return 77;
    }
    constexpr int kPrimary = 0, kPeer = 1;
    constexpr std::size_t kPiece  = 3ULL << 20;  // about one Q8_0 expert record
    constexpr std::size_t kPieces = 512;
    constexpr std::size_t kBytes  = kPiece * kPieces; // 1.5 GiB

    int to_primary = 0, to_peer = 0;
    require(cudaDeviceCanAccessPeer(&to_primary, kPrimary, kPeer), "cudaDeviceCanAccessPeer");
    require(cudaDeviceCanAccessPeer(&to_peer, kPeer, kPrimary), "cudaDeviceCanAccessPeer");
    std::printf("primary %s, peer %s; peer access: primary reads peer %d, peer reads primary %d\n",
                name_of(kPrimary).c_str(), name_of(kPeer).c_str(), to_primary, to_peer);

    // The source on the peer, filled from a pinned host pattern.
    void* host = nullptr;
    require(cudaSetDevice(kPrimary), "cudaSetDevice");
    require(cudaHostAlloc(&host, kBytes, cudaHostAllocPortable), "cudaHostAlloc");
    auto* bytes = static_cast<std::uint8_t*>(host);
    std::uint32_t state = 20261215U;
    for (std::size_t i = 0; i < kBytes; i += 4) {
        state = state * 1664525U + 1013904223U;
        std::memcpy(bytes + i, &state, 4);
    }
    void* source = nullptr;
    require(cudaSetDevice(kPeer), "cudaSetDevice");
    require(cudaMalloc(&source, kBytes), "cudaMalloc on the peer");
    require(cudaMemcpy(source, host, kBytes, cudaMemcpyHostToDevice), "upload to the peer");
    require(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    require(cudaSetDevice(kPrimary), "cudaSetDevice");
    void* destination = nullptr;
    require(cudaMalloc(&destination, kBytes), "cudaMalloc on the primary");
    cudaStream_t stream = nullptr;
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    if (to_primary != 0) {
        const cudaError_t enabled = cudaDeviceEnablePeerAccess(kPeer, 0);
        if (enabled != cudaSuccess && enabled != cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            std::printf("cudaDeviceEnablePeerAccess refused: %s (copies are staged by the driver)\n",
                        cudaGetErrorString(enabled));
        }
    }

    // Warm-up, then the measured copies, all issued here: the primary's thread, the primary current.
    require(cudaMemcpyPeerAsync(destination, kPrimary, source, kPeer, kPiece, stream), "cudaMemcpyPeerAsync");
    require(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    require(cudaMemset(destination, 0, kBytes), "cudaMemset");

    auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kPieces; ++i) {
        require(cudaMemcpyPeerAsync(static_cast<std::uint8_t*>(destination) + i * kPiece, kPrimary,
                                    static_cast<const std::uint8_t*>(source) + i * kPiece, kPeer, kPiece, stream),
                "cudaMemcpyPeerAsync");
    }
    const double issued = seconds_since(start);
    require(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    const double pieces = seconds_since(start);
    std::printf("peer -> primary, %zu pieces of %zu MiB: %.2f GB/s (the calls returned after %.3f s of %.3f)\n",
                kPieces, kPiece >> 20, static_cast<double>(kBytes) / 1e9 / pieces, issued, pieces);

    std::vector<std::uint8_t> back(kBytes);
    require(cudaMemcpy(back.data(), destination, kBytes, cudaMemcpyDeviceToHost), "download");
    check(std::memcmp(back.data(), host, kBytes) == 0, "the pieces copied from the peer equal the source bytes");

    require(cudaMemset(destination, 0, kBytes), "cudaMemset");
    start = std::chrono::steady_clock::now();
    require(cudaMemcpyPeerAsync(destination, kPrimary, source, kPeer, kBytes, stream), "cudaMemcpyPeerAsync");
    require(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    std::printf("peer -> primary, one piece of %zu MiB: %.2f GB/s\n", kBytes >> 20,
                static_cast<double>(kBytes) / 1e9 / seconds_since(start));
    require(cudaMemcpy(back.data(), destination, kBytes, cudaMemcpyDeviceToHost), "download");
    check(std::memcmp(back.data(), host, kBytes) == 0, "the single copy from the peer equals the source bytes");

    // The copy the engine does today: pinned host memory to the primary, in the same pieces.
    start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kPieces; ++i) {
        require(cudaMemcpyAsync(static_cast<std::uint8_t*>(destination) + i * kPiece, bytes + i * kPiece, kPiece,
                                cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync");
    }
    require(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    std::printf("pinned host -> primary, %zu pieces of %zu MiB: %.2f GB/s\n", kPieces, kPiece >> 20,
                static_cast<double>(kBytes) / 1e9 / seconds_since(start));

    (void)cudaStreamDestroy(stream);
    (void)cudaFree(destination);
    (void)cudaSetDevice(kPeer);
    (void)cudaFree(source);
    (void)cudaSetDevice(kPrimary);
    (void)cudaFreeHost(host);
    if (failures == 0) { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
