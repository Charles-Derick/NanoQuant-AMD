#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstring>

#define CHECK(cmd) do { \
    hipError_t error = (cmd); \
    if (error != hipSuccess) { \
        std::cerr << #cmd << ": " \
                  << hipGetErrorString(error) << std::endl; \
        std::exit(1); \
    } \
} while (0)

__global__ void vector_add(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
        c[i] = a[i] + b[i];
}

int main() {
    int count = 0;
    CHECK(hipGetDeviceCount(&count));

    int selected = -1;
    hipDeviceProp_t prop{};

    for (int i = 0; i < count; ++i) {
        CHECK(hipGetDeviceProperties(&prop, i));
        if (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 &&
            (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':')) {
            selected = i;
            break;
        }
    }

    if (selected < 0) {
        std::cerr << "gfx1200 HIP device not found\n";
        return 1;
    }

    CHECK(hipSetDevice(selected));

    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Architecture: " << prop.gcnArchName << "\n";
    std::cout << "VRAM: "
              << prop.totalGlobalMem / 1073741824.0
              << " GiB\n";

    const int N = 1 << 20;
    const size_t bytes = N * sizeof(float);

    std::vector<float> a(N, 2.0f);
    std::vector<float> b(N, 3.0f);
    std::vector<float> c(N);

    float *da, *db, *dc;

    CHECK(hipMalloc(&da, bytes));
    CHECK(hipMalloc(&db, bytes));
    CHECK(hipMalloc(&dc, bytes));

    CHECK(hipMemcpy(da, a.data(), bytes,
                    hipMemcpyHostToDevice));

    CHECK(hipMemcpy(db, b.data(), bytes,
                    hipMemcpyHostToDevice));

    vector_add<<<(N + 255) / 256, 256>>>(
        da, db, dc, N
    );

    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    CHECK(hipMemcpy(c.data(), dc, bytes,
                    hipMemcpyDeviceToHost));

    int errors = 0;

    for (int i = 0; i < N; i++) {
        if (c[i] != 5.0f)
            errors++;
    }

    CHECK(hipFree(da));
    CHECK(hipFree(db));
    CHECK(hipFree(dc));

    std::cout << "Elements tested: " << N << "\n";
    std::cout << "Errors: " << errors << "\n";

    if (errors == 0) {
        std::cout << "GPU COMPUTATION PASSED\n";
        return 0;
    }

    std::cout << "GPU COMPUTATION FAILED\n";
    return 1;
}
