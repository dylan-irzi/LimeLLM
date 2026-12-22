// Adapter for the pinned ggml CPU backend and RKNN Runtime 2.3.2.
// One CLI process owns one graph. Never share this state across parallel requests.
#include "accelerator.hpp"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "rknn_matmul_api.h"
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

extern "C" {
void *edge_new(int, uint64_t, bool);
void edge_release(void *);
NpuStats edge_stats(const void *);
int edge_plan(void *,size_t,const char *);
void *edge_borrow(void *,size_t);
bool edge_execute(void *,size_t,const float *,float *,bool,uint64_t,uint64_t);
bool __real_ggml_cpu_extra_compute_forward(ggml_compute_params *,ggml_tensor *);
}

namespace {
using Clock=std::chrono::steady_clock;
constexpr int K=1536, N=6144;
constexpr int width=N/3;
std::vector<float> reference_output;
void *engine=nullptr;
int rows=0;
std::unique_ptr<gguf_context,decltype(&gguf_free)> metadata(nullptr,gguf_free);
std::ifstream weights;

struct Job {
    rknn_matmul_ctx ctx{};
    rknn_tensor_mem *a=nullptr,*b=nullptr,*c=nullptr;
    bool created=false;
    int m;
    ~Job(){
        if (a) rknn_destroy_mem(ctx,a);
        if (b) rknn_destroy_mem(ctx,b);
        if (c) rknn_destroy_mem(ctx,c);
        if (created) rknn_matmul_destroy(ctx);
    }
};

void require(bool ok,const char *what){
    if(!ok) throw std::runtime_error(what);
}

// K is a multiple of 8. Use hardware conversions even when ggml was built
// with the generic scalar conversion routines.
void to_half(const float *src, uint16_t *dst, int count) {
    for(int i=0;i<count;i+=8){
        auto h=vcvt_f16_f32(vld1q_f32(src+i));
        auto both=vcvt_high_f16_f32(h,vld1q_f32(src+i+4));
        vst1q_u16(dst+i,vreinterpretq_u16_f16(both));
    }
}

// Read only the selected rows from disk. ggml may already have repacked
// its own Q4_0 weights, so interpreting tensor->data as plain GGUF is unsafe.
void pack(Job &job, const char *name, const rknn_matmul_tensor_attr &attr,int shard){
    const auto id=gguf_find_tensor(metadata.get(),name);
    require(id>=0 && gguf_get_tensor_type(metadata.get(),id)==GGML_TYPE_Q4_0,"GGUF format");
    const auto *ne=gguf_get_tensor_ne(metadata.get(),id);
    require(ne[0]==K && ne[1]==N && ne[2]==1 && ne[3]==1,"GGUF dimensions");
    require(attr.n_dims==4 && attr.dims[0]==width/16 && attr.dims[1]==K/32 &&
            attr.dims[2]==16 && attr.dims[3]==32,"unexpected RK3588 native layout");
    weights.clear();
    const auto bytes=ggml_row_size(GGML_TYPE_Q4_0,K);
    weights.seekg(gguf_get_data_offset(metadata.get())+gguf_get_tensor_offset(metadata.get(),id)+shard*width*bytes);
    const auto unpack=ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float;
    require(unpack!=nullptr,"Q4 decoder");
    std::vector<char> src(bytes*16);
    float f[K];
    ggml_fp16_t h[K];
    auto *dst=static_cast<ggml_fp16_t *>(job.b->virt_addr);
    for(int base=0;base<width;base+=16){
        require(bool(weights.read(src.data(),src.size())),"short weight read");
        for(int i=0;i<16;++i){
            unpack(src.data()+i*bytes,f,K);
            to_half(f,h,K);
            for(int k=0;k<K;k+=32)
                std::memcpy(dst+base*K+k*16+i*32,h+k,32*sizeof(*h));
        }
    }
}

// Only this architecture's early, dense Q4 projections are eligible.
// All workers must agree on eligibility before entering any barrier.
int projection(ggml_tensor *op){
    if (!engine || op->op!=GGML_OP_MUL_MAT || op->type!=GGML_TYPE_F32 ||
        op->ne[1]!=rows || op->ne[0]!=N || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(op)) return -1;
    auto *w=op->src[0], *x=op->src[1];
    if (w->type!=GGML_TYPE_Q4_0 || w->ne[0]!=K || w->ne[1]!=N ||
        x->type!=GGML_TYPE_F32 || x->ne[0]!=K || x->ne[1]!=rows ||
        !ggml_is_matrix(x) || !ggml_is_matrix(w) || !ggml_is_contiguous(x) ||
        !w->buffer || std::strcmp(ggml_backend_buffer_name(w->buffer),"CPU_REPACK")!=0) return -1;
    int layer=-1, offset=0;
    if (std::sscanf(w->name,"blk.%d.ffn_%n",&layer,&offset)!=1 ||
        !offset || layer<0 || layer>=15) return -1;
    if (!std::strcmp(w->name+offset,"up.weight")) return 2*layer;
    if (!std::strcmp(w->name+offset,"gate.weight")) return 2*layer+1;
    return -1;
}
} // namespace

Accelerator::Accelerator(const std::string &file,int block,uint64_t budget,bool automatic){
    if(!budget) return;
    metadata.reset(gguf_init_from_file(file.c_str(),{true,nullptr}));
    weights.open(file,std::ios::binary);
    require(metadata && weights,"Cannot open GGUF for RKNN");
    rows=block;
    reference_output.resize(rows*N);
    engine=edge_new(block,budget,automatic);
}
Accelerator::~Accelerator(){
    if(engine) edge_release(engine);
    engine=nullptr;
    metadata.reset();
    if(weights.is_open()) weights.close();
}
NpuStats Accelerator::stats() const {return engine?edge_stats(engine):NpuStats{};}

struct Group {
    Job jobs[3];
    bool ok[3]{};
};

extern "C" void *edge_rk_open(const char *name,int m,uint64_t budget,uint64_t *bytes) noexcept {
    try {
        auto job=std::make_unique<Group>();
        *bytes=0;
        for(int shard=0;shard<3;++shard){
        auto &j=job->jobs[shard];
        j.m=m;
        rknn_matmul_info info{};
        info.M=m; info.K=K; info.N=width;
        info.type=RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
        info.B_layout=1;
        rknn_matmul_io_attr io{};
        require(rknn_matmul_create(&j.ctx,&info,&io)==0,"create");
        j.created=true;
        require(!rknn_matmul_set_core_mask(j.ctx,static_cast<rknn_core_mask>(1<<shard)),"core");
        *bytes+=uint64_t(io.A.size)+io.B.size+io.C.size;
        require(*bytes<=budget && io.A.size==m*K*2u && io.B.size==width*K*2u &&
                io.C.size==m*width*2u,"buffer size or budget");
        auto alloc=[&](unsigned size,bool immutable=false){
            auto *mem=rknn_create_mem2(j.ctx,size,immutable ?
                RKNN_FLAG_MEMORY_NON_CACHEABLE : RKNN_FLAG_MEMORY_CACHEABLE);
            if(mem && (!mem->virt_addr || mem->size<size)){
                rknn_destroy_mem(j.ctx,mem);
                return static_cast<rknn_tensor_mem*>(nullptr);
            }
            return mem;
        };
        j.a=alloc(io.A.size); j.b=alloc(io.B.size,true); j.c=alloc(io.C.size);
        require(j.a && j.b && j.c,"allocation");
        pack(j,name,io.B,shard);
        require(!rknn_matmul_set_io_mem(j.ctx,j.a,&io.A) &&
                !rknn_matmul_set_io_mem(j.ctx,j.b,&io.B) &&
                !rknn_matmul_set_io_mem(j.ctx,j.c,&io.C),"bind");
        }
        return job.release();
    } catch(const std::exception &ex){
        std::fprintf(stderr,"RKNN %s: %s, using CPU\n",name,ex.what());
        return nullptr;
    }
}
extern "C" void edge_rk_close(void *job){ delete static_cast<Group*>(job); }
static void run(Group *group,int shard,const float *x,float *out){
    auto &j=group->jobs[shard];
    to_half(x,static_cast<uint16_t*>(j.a->virt_addr),j.m*K);
    group->ok[shard]=rknn_matmul_run(j.ctx)==0;
    if(!group->ok[shard]) return;
    auto *src=static_cast<const uint16_t*>(j.c->virt_addr);
    for(int r=0;r<j.m;++r) {
        auto *dst=out+r*N+shard*width;
        for(int c=0;c<width;c+=8){
            auto h=vreinterpretq_f16_u16(vld1q_u16(src+r*width+c));
            vst1q_f32(dst+c,vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst+c+4,vcvt_high_f32_f16(h));
        }
    }
}

// Linker wrapping keeps llama.cpp unmodified. Every ggml worker visits this
// node. Worker zero owns Rust state. Workers 0..2 run disjoint NPU shards.
extern "C" bool __wrap_ggml_cpu_extra_compute_forward(ggml_compute_params *p,ggml_tensor *op){
    const int index=projection(op);
    if(index<0 || p->nth<3) return __real_ggml_cpu_extra_compute_forward(p,op);
    static int route;
    static bool used;
    static Group *group;
    Clock::time_point begin{};
    if(p->ith==0){
        route=edge_plan(engine,index,op->src[0]->name);
        group=route ? static_cast<Group*>(edge_borrow(engine,index)) : nullptr;
        begin=Clock::now();
    }
    ggml_barrier(p->threadpool);
    const int choice=route;
    if(choice==0) return __real_ggml_cpu_extra_compute_forward(p,op);
    const bool check=choice==1;
    bool computed=false;
    if(check) {
        computed=__real_ggml_cpu_extra_compute_forward(p,op);
        ggml_barrier(p->threadpool);
    }
    auto *y=static_cast<float*>(op->data);
    auto *target=check ? reference_output.data() : y;
    auto start=Clock::now();
    ggml_barrier(p->threadpool);
    if(p->ith<3) run(group,p->ith,static_cast<const float*>(op->src[1]->data),target);
    ggml_barrier(p->threadpool);
    if(p->ith==0){
        using us=std::chrono::microseconds;
        const bool ok=group->ok[0] && group->ok[1] && group->ok[2] && (!check || computed);
        used=edge_execute(engine,index,ok ? target : nullptr,y,check,
             std::chrono::duration_cast<us>(start-begin).count(),
             std::chrono::duration_cast<us>(Clock::now()-start).count());
    }
    ggml_barrier(p->threadpool);
    if(check) return computed;
    return used || __real_ggml_cpu_extra_compute_forward(p,op);
}
