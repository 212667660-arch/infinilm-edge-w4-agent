"""Host-only indexing test: compile the two real kernel bodies with scalar stand-ins."""
from pathlib import Path
import subprocess
import tempfile

PRELUDE = r'''
#include <cstdint>
#include <cstdio>
#include <vector>
#define __global__
using __maca_bfloat16 = float;
float __float2bfloat16(float x) { return x; }
float __bfloat162float(float x) { return x; }
struct { unsigned x; } blockIdx, blockDim, threadIdx;
'''
CHECK = r'''
int main() {
    const unsigned lanes[] = {0,2,4,6,1,3,5,7};
    unsigned long long checked = 0;
    for (unsigned k : {3u, 128u, 384u, 5120u}) {
        for (unsigned n : {8u, 24u, 264u}) {
            unsigned size = k == 3 ? 1 : 128;
            unsigned groups = k / size;
            std::vector<uint32_t> w(k*n/8), z(groups*n/8);
            std::vector<float> scales(groups*n), expected(k*n+8, -10000);
            auto q = [](unsigned r, unsigned c) { return (r*7 + c*3 + c/8) % 16; };
            auto zero = [](unsigned g, unsigned c) { return (g*11 + c*5 + 9) % 16; };
            for (unsigned r=0; r<k; ++r) {
                unsigned g = r/size;
                for (unsigned c=0; c<n; ++c) {
                    unsigned col = (c/8)*8 + lanes[c%8];
                    w[(r*n+c)/8] |= q(r,col) << (4*(c%8));
                    if (r%size == 0) {
                        z[(g*n+c)/8] |= zero(g,col) << (4*(c%8));
                        scales[g*n+c] = float(1+(g+3*c)%7)/8;
                    }
                    expected[r*n+c] = (int(q(r,c)) - int(zero(g,c))) * scales[g*n+c];
                }
            }
            blockDim.x=256;
            for (unsigned width : {1u,8u}) {
                std::vector<float> decoded(k*n+8,-10000);
                auto kernel = width == 1 ? unpack_awq : unpack_words;
                for (blockIdx.x=0; blockIdx.x<(k*n/width+255)/256; ++blockIdx.x)
                    for (threadIdx.x=0; threadIdx.x<blockDim.x; ++threadIdx.x)
                        kernel(w.data(),z.data(),scales.data(),decoded.data(),k,n,groups);
                if (decoded != expected) {
                    std::fprintf(stderr,"mismatch: K=%u N=%u width=%u\n",k,n,width);
                    return 1;
                }
                checked += k*n;
            }
        }
    }
    std::printf("PASS host indexing: 12 shapes x 2 paths, %llu values, tail guards intact\n",checked);
}
'''


def main():
    src = Path(__file__).with_name('provider.maca').read_text(encoding='utf8')
    kernels = src[src.index('__global__ void unpack_awq'):src.index('int project_awq_impl')]
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'check'
        subprocess.run(['g++', '-x', 'c++', '-std=c++17', '-O2', '-o', str(binary), '-'],
                       input=PRELUDE + kernels + CHECK, text=True, check=True, timeout=60)
        subprocess.run([str(binary)], check=True, timeout=30)


if __name__ == '__main__':
    main()
