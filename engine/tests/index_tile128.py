"""Simulate the two CUDA kernel bodies, one CTA at a time. No CUDA runtime."""
from pathlib import Path
import subprocess
import sys
import tempfile

src = (Path(__file__).resolve().parents[1] / "src/ds4/ds4_kernels.cu").read_text()


def kernel(name):
    start = src.index(" " + name + "(")
    code = src[start:src.index("\n}", start) + 2]
    return "Task" + (code.replace("__syncthreads();", "co_await std::suspend_always{};")
                     .replace("extern __shared__ float qs[];", "static float qs[4128];")
                     .replace("__shared__", "static").replace("return;", "co_return;"))


cpp = r"""
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
struct Task {
    struct promise_type {
        Task get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    std::coroutine_handle<promise_type> handle;
};
struct {int x,y;} threadIdx, blockIdx, blockDim;
struct Rows { int n[3], k[3]; };
struct KeyRows { const void* p[3]; };
struct uint4 { uint32_t v[4]; };
void pdl_wait() {}
void pdl_trigger() {}
void rows_at(Rows r,int t,int& n,int& k) { n=r.n[t]; k=r.k[t]; }
constexpr int kKvFp4p=3;
constexpr size_t kv_row_bytes(int, int) { return 80; }
float ue8m0_val(uint32_t b) { return std::bit_cast<float>(b<<23); }
float bf16f(uint16_t b) { return std::bit_cast<float>(uint32_t(b)<<16); }
float e2m1_val14(uint32_t c) {
    constexpr float v[]={0,.5,1,1.5,2,3,4,6};
    return (c&8 ? -1.f : 1.f)*v[c&7]/16384;
}
""" + kernel("index_score_tile128_kernel") + """
template<int HD, int KF>
""" + kernel("index_score_kernel") + r"""
int main() {
    std::mt19937 rng(1875);
    int count=0;
    for (int n : {1,7,127,128,129,255,256,257,5000,11250}) for (bool sparse : {false,true}) {
        int ss=n+7, cs=(n+7)/8+3;
        Rows lim{{n,n-1,n/2},{cs-3,cs-4,0}};
        std::vector<float> q(3*4096), w(3*64), a(3*ss,-99), b=a;
        std::vector<uint8_t> k(80*n);
        std::vector<int> c(3*cs,-100);
        for (auto& x:q) x=(int(rng()%2049)-1024)/317.f;
        for (auto& x:w) x=(int(rng()%2049)-1024)/113.f;
        for (int i=0;i<80*n;++i) k[i]=i%80<64 ? rng() : (i%113 ? 110+rng()%33 : 0);
        for (int t=0;t<3;++t) for (int j=0;j<lim.k[t];++j) c[t*cs+j]=lim.k[t]-1-j;
        auto cand=sparse ? c.data() : nullptr;
        for (int width : {256,128}) for (int t=0;t<3;++t) for (int base=0;base<n;base+=width) {
            blockIdx={base/width,t}; blockDim.x=width;
            std::vector<Task> tasks;
            for (int i=0;i<width;++i) tasks.push_back(width==256 ?
                index_score_kernel<128,3>(q.data(),w.data(),k.data(),{},0,32,n,cand,cs,8,lim,a.data(),ss):
                index_score_tile128_kernel(q.data(),w.data(),k.data(),n,cand,cs,8,lim,b.data(),ss));
            for (int phase=0;phase<(width==256?2:3);++phase) for (int i=0;i<width;++i) {
                threadIdx.x=i;
                assert(!tasks[i].handle.done());
                tasks[i].handle.resume();
            }
            for (auto task:tasks) { assert(task.handle.done()); task.handle.destroy(); }
        }
        for (int i=0;i<3*ss;++i) {
            if (std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) {
                std::fprintf(stderr,"n=%d sparse=%d i=%d ref=%a tile=%a\n",n,sparse,i,a[i],b[i]);
                return 1;
            }
            if (i%ss>=n) assert(a[i]==-99);
            else ++count;
        }
    }
    printf("%d scores identical\n",count);
}
"""
if "--emit" in sys.argv:
    print(cpp)
else:
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "parity"
        subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-x", "c++",
                        "-", "-o", exe], input=cpp, text=True, check=True)
        subprocess.run([exe], check=True)
