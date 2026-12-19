#include "ds4_q6_ref.hpp"

namespace maya::ds4::gguf {
void q6_bench_quant(const iq::MvJob*, const x3::MvJob*, int, cudaStream_t);
}

static int q6_bench() {
    namespace iq = gg::iq;
    int devices = 0;
    CU(cudaGetDeviceCount(&devices));
    if (devices != 1) return 2;
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    if (!gg::prepare(s)) return 3;
    gg::q8_mode(3);
    cudaEvent_t start, stop;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&stop));
    struct Shape { const char* name; int k, jobs, rows[4]; };
    const Shape shapes[] = {
        {"qa_kv",5120,2,{1280,512}}, {"qb",1280,1,{16384}},
        {"oa",4096,4,{1024,1024,1024,1024}}, {"ob",4096,1,{5120}}, {"engram",6144,1,{25600}}
    };
    std::puts("shape,B,op,bytes,us,GB_s");
    for (auto shape : shapes) {
        const int k = shape.k, n = shape.jobs, inputs = n == 2 ? 1 : n;
        const size_t ld = size_t(k)/256*210;
        int rows = 0;
        for (int j = 0; j < n; ++j) rows += shape.rows[j];
        const size_t bytes = rows*ld;
        std::vector<uint8_t> w(bytes);
        for (auto& v : w) v = rng();
        for (size_t i = 209; i < bytes; i += 210) w[i] = 36 | (w[i]&3);
        std::vector<float> x(inputs*k*8);
        for (auto& v : x) v = frand(2.f);
        std::fill_n(x.begin(),32,0.f);
        auto dw = dev(w);
        auto dx = dev(x);
        auto dq = dev(std::vector<int8_t>(x.size()));
        auto dd = dev(std::vector<float>(x.size()/32));
        auto dy = dev(std::vector<float>(rows*8));
        for (int B = 1; B <= 8; ++B) {
            x3::Mat mat[4]{};
            x3::MvJob job[4]{};
            iq::MvJob raw[4]{};
            for (int j = 0, r = 0; j < n; r += shape.rows[j++]) {
                const int offset = (j%inputs)*k*8;
                auto& m = mat[j];
                m.fmt = gg::kFmtGG;
                m.gg_type = iq::kQ6_K;
                m.raw = dw + r*ld;
                m.k = k;
                m.n = shape.rows[j];
                auto& a = job[j];
                a.m = &m;
                a.xf = dx + offset;
                a.xf_cs = k;
                a.ncol = B;
                a.y = dy + r*B;
                a.y_cs = m.n;
                a.alpha = 1.f;
                raw[j] = {dw+r*ld,ld,iq::kQ6_K,k,m.n,B,dq+offset,dd+offset/32,a.y,size_t(m.n)};
            }
            auto quant = [&] { gg::q6_bench_quant(raw, job, inputs, s); };
            auto full = [&] { if (!gg::mv(job,n,s)) std::exit(4); };
            auto gemv = [&] { if (!iq::mv(raw,n,s)) std::exit(5); };
            auto measure = [&](const char* op, size_t traffic, auto launch) {
                for (int i = 0; i < 10; ++i) launch();
                float times[7];
                for (float& us : times) {
                    CU(cudaEventRecord(start,s));
                    for (int i = 0; i < 50; ++i) launch();
                    CU(cudaEventRecord(stop,s));
                    CU(cudaEventSynchronize(stop));
                    CU(cudaEventElapsedTime(&us,start,stop));
                    us *= 1000.f/50;
                }
                std::sort(times,times+7);
                std::printf("%s,%d,%s,%zu,%.4f,%.3f\n",shape.name,B,op,traffic,times[3],traffic/(1000.*times[3]));
                std::fflush(stdout);
            };
            measure("q8",size_t(inputs)*B*k/32*(128+32+4),quant);
            std::vector<float> ref;
            for (int fast : {0,1}) {
                iq::q6k_set(fast);
                for (int isolated : {0,1}) {
                    CU(cudaMemsetAsync(dy,0xff,rows*B*sizeof(float),s));
                    if (isolated) gemv(); else full();
                    CU(cudaStreamSynchronize(s));
                    auto got = host(dy,rows*B);
                    if (ref.empty()) {
                        ref = got;
                        for (int j = 0, r = 0; j < n; r += shape.rows[j++]) {
                            const int h = shape.rows[j];
                            for (int c = 0; c < B; ++c)
                                for (int i : {0,1,2,3,4,5,6,7,h-1}) {
                                    const float v = q6_reference(w.data()+(r+i)*ld,x.data()+((j%inputs)*8+c)*k,k);
                                    if (std::memcmp(&v,&ref[r*B+c*h+i],4)) {
                                        std::fprintf(stderr,"CPU %s B=%d job=%d row=%d col=%d\n",shape.name,B,j,i,c);
                                        return 6;
                                    }
                                }
                        }
                    }
                    if (std::memcmp(ref.data(),got.data(),got.size()*sizeof(float))) {
                        std::fprintf(stderr,"GPU %s B=%d fast=%d isolated=%d\n",shape.name,B,fast,isolated);
                        return 7;
                    }
                    if (isolated) measure(fast ? "warp" : "mv_nc",bytes,gemv);
                    else measure(fast ? "full_warp" : "full_base",bytes,full);
                }
            }
        }
        CU(cudaFree(dw)); CU(cudaFree(dx)); CU(cudaFree(dq)); CU(cudaFree(dd)); CU(cudaFree(dy));
    }
    CU(cudaEventDestroy(start)); CU(cudaEventDestroy(stop)); CU(cudaStreamDestroy(s));
    return 0;
}
