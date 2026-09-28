#include "flowtt.cuh"
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include <stdio.h>
#include <stdlib.h>

//#include <cuda_pipeline_primitives.h>
//#include <cuda_runtime.h>
//#include <cuda_runtime_api.h>
//#include <mma.h>

#include <cublasdx.hpp>
#include <cute/tensor.hpp>

#ifndef Q_1
#define Q_1 2
#endif

#ifndef Q_2
#define Q_2 4
#endif

#ifndef Q_3
#define Q_3 4
#endif

#ifndef TT_RANK_1
#define TT_RANK_1 32
#endif

#ifndef TT_RANK_2
#define TT_RANK_2 32
#endif

#ifndef ARCH_CODE
#define ARCH_CODE 890
#endif

#ifndef PIPE_STAGES
#define PIPE_STAGES 4
#endif

constexpr int32_t vector_dim = Q_1 * Q_2 * Q_3;
constexpr int32_t a_smem_size = Q_1 * TT_RANK_1;
constexpr int32_t b_smem_size = (TT_RANK_1 / PIPE_STAGES) * Q_2 * TT_RANK_2 * 2;
constexpr int32_t c_smem_size = Q_1 * Q_2 * TT_RANK_2;
constexpr int32_t d_smem_size = TT_RANK_2 * Q_3 * 2;
constexpr int32_t e_smem_vec_num = (1 < (a_smem_size + b_smem_size - d_smem_size)/vector_dim) ? (a_smem_size + b_smem_size - d_smem_size)/vector_dim : 1;
constexpr int prefix_chunk_size = e_smem_vec_num*4;
constexpr int fsa =
  (c_smem_size + 
    a_smem_size + 
    b_smem_size) *
  sizeof(value_type);
constexpr int fsb = 
  (c_smem_size + 
    d_smem_size + 
    vector_dim * e_smem_vec_num) * 
    sizeof(value_type);
constexpr size_t forward_shared_mem_bytes = (fsa > fsb) ? fsa : fsb;
int forward_griddim = 16;
int forward_blockdim = 128;
constexpr int32_t bw_e_smem_vec_num = e_smem_vec_num;
constexpr int bw_prefix_chunk_size = bw_e_smem_vec_num*4;
constexpr size_t backward_shared_mem_bytes = forward_shared_mem_bytes + c_smem_size* sizeof(value_type); // forward에서 사용한 공유 메모스에 C의 그래디언트를 저장하기 위한 공간 추가
// constexpr int32_t bw_e_smem_vec_num = (TT_RANK_2 < Q_1) ? 1 : TT_RANK_2 / Q_1; // C의 그래디언트를 저장하기 위한 Shared Memory에 몇 개의 벡터를 저장할 수 있는지 계산
// constexpr int bw_prefix_chunk_size = bw_e_smem_vec_num*4;
// constexpr int bsa =
//   (a_smem_size + b_smem_size) *
//   sizeof(value_type);
// constexpr int bsb = 
//   (d_smem_size) *
//     sizeof(value_type);
// constexpr size_t backward_shared_mem_bytes = (c_smem_size*2 + vector_dim * bw_e_smem_vec_num)*sizeof(value_type) + ((bsa > bsb) ?  bsa : bsb);
int backward_griddim = 16;
int backward_blockdim = 128;


// set l2 cache limit, blockdim of forward and backward
//  must execute at model __init__ phase

//using namespace nvcuda;

using BLAS1 =
    decltype(cublasdx::Size<Q_1, Q_2 * TT_RANK_2, TT_RANK_1 / PIPE_STAGES>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::row_major, cublasdx::row_major,
                                   cublasdx::row_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());
using BLAS2 =
    decltype(cublasdx::Size<Q_1 * Q_2, Q_3, TT_RANK_2>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::row_major, cublasdx::row_major,
                                   cublasdx::row_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());

using BLAS3 = //C.T = B.T * A.T
    decltype(cublasdx::Size<TT_RANK_2 * Q_2, Q_1, TT_RANK_1 / PIPE_STAGES>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::col_major, cublasdx::col_major,
                                   cublasdx::col_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());

using BLAS4 = // gC = gE * D.T
    decltype(cublasdx::Size<Q_1 * Q_2, TT_RANK_2, Q_3>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::row_major, cublasdx::col_major,
                                   cublasdx::row_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());


using BLAS5 = // gD = C.T * gE
    decltype(cublasdx::Size<TT_RANK_2, Q_3, Q_1 * Q_2>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::col_major, cublasdx::row_major,
                                   cublasdx::row_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());
using BLAS6 = // gA = gC * B.T
    decltype(cublasdx::Size<Q_1, TT_RANK_1 / PIPE_STAGES, Q_2 * TT_RANK_2>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::row_major, cublasdx::col_major,
                                   cublasdx::row_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());

using BLAS7 = // gB = A.T * gC
    decltype(cublasdx::Size<TT_RANK_1*2 / PIPE_STAGES, Q_2 * TT_RANK_2, Q_1>() +
             cublasdx::Precision<value_type>() +
             cublasdx::Type<cublasdx::type::real>() +
             cublasdx::Arrangement<cublasdx::col_major, cublasdx::row_major,
                                   cublasdx::row_major>() +
             cublasdx::Function<cublasdx::function::MM>() + cublasdx::Block() +
             // cublasdx::BlockDim<blockdim>() +
             cublasdx::SM<ARCH_CODE>());

constexpr int64_t pipe = PIPE_STAGES;        
constexpr int64_t q1 = Q_1; // Q1
constexpr int64_t q2 = Q_2; // Q2
constexpr int64_t q3 = Q_3; // Q3
constexpr int64_t r1_p = TT_RANK_1 / PIPE_STAGES; // Q1*Q2
constexpr int64_t r1 = TT_RANK_1;
constexpr int64_t r2 = TT_RANK_2; // Q3

__device__ auto make_gA(value_type *__restrict__ tt_core_1_ptr,
                        int32_t gmem_idx) {
  constexpr int64_t a_size = q1 * r1;
  int64_t calculated_offset = a_size * gmem_idx;
  value_type *gA_ptr = tt_core_1_ptr + calculated_offset;
  constexpr auto gA_layout = cute::make_layout(
      cute::make_shape(cute::Int<pipe>{}, cute::Int<q1>{}, cute::Int<r1_p>{}), // (PIPE_STAGES, Q1, R1/PIPE_STAGES)
      cute::make_stride(cute::Int<r1_p>{}, cute::Int<r1>{}, cute::Int<1>{})
    );
  return cublasdx::make_tensor(cute::make_gmem_ptr(gA_ptr), gA_layout);
}

__device__ auto make_gB(value_type *__restrict__ tt_core_2_ptr,
                        int32_t gmem_idx) {
  constexpr int64_t b_size = r1 * q2 * r2;
  int64_t calculated_offset = b_size * gmem_idx;
  value_type *gB_ptr = tt_core_2_ptr + calculated_offset;
  constexpr auto gB_layout = cute::make_layout(
      cute::make_shape(cute::Int<pipe>{}, cute::Int<r1_p>{}, cute::Int<q2*r2>{}),
      cute::LayoutRight{}
    );
  return cublasdx::make_tensor(cute::make_gmem_ptr(gB_ptr), gB_layout);
}

__device__ auto make_gC(value_type *__restrict__ intermediate_buffer_ptr,
                         int32_t gmem_idx) {
  constexpr int64_t c_size = q1 * q2 * r2;
  int64_t calculated_offset = c_size * gmem_idx;
  value_type *gC_ptr = intermediate_buffer_ptr + calculated_offset;
  constexpr auto gC_layout = cute::make_layout(
      cute::make_shape(cute::Int<q1*q2>{}, cute::Int<r2>{}),
      cute::LayoutRight{}
    );
  return cublasdx::make_tensor(cute::make_gmem_ptr(gC_ptr), gC_layout);
}

__device__ auto make_gD(value_type *__restrict__ tt_core_3_ptr,
                        int32_t gmem_idx) {
  constexpr int64_t d_size = r2 * q3;
  int64_t calculated_offset = d_size * gmem_idx;
  value_type *gD_ptr = tt_core_3_ptr + calculated_offset;
  constexpr auto gD_layout = cute::make_layout(
      cute::make_shape(cute::Int<r2>{}, cute::Int<q3>{}), 
      cute::LayoutRight{}
    );
  return cublasdx::make_tensor(cute::make_gmem_ptr(gD_ptr), gD_layout);
}

__device__ auto make_gC_T(value_type *__restrict__ intermediate_buffer_ptr,
                         int32_t gmem_idx) {
  constexpr int64_t c_size = q1 * q2 * r2;
  int64_t calculated_offset = c_size * gmem_idx;
  value_type *gC_ptr = intermediate_buffer_ptr + calculated_offset;
  constexpr auto gC_layout = cute::make_layout(
      cute::make_shape(cute::Int<r2>{}, cute::Int<q1*q2>{}),
      cute::LayoutLeft{}
    );
  return cublasdx::make_tensor(cute::make_gmem_ptr(gC_ptr), gC_layout);
}

__global__ void tt_lookup_3d_forward_kernel(
    // value_type *__restrict__ test_unique_ptr,
    
    const int32_t num_prefixs,
    const int32_t unique_length,
    const int32_t p1_shape,

    value_type *__restrict__ tt_core_1_ptr,
    value_type *__restrict__ tt_core_2_ptr,
    value_type *__restrict__ tt_core_3_ptr,    
    
    const int32_t *__restrict__ unique_I12_ptr,
    const int32_t *__restrict__ unique_I3_ptr,
    
    const int32_t *__restrict__ unique_offsets_ptr,
    const int32_t *__restrict__ reduce_offsets_ptr,        //  unique offset
    const int32_t *__restrict__ reduce_unique_indices_ptr, //  unique reduce index
    const int32_t *__restrict__ sorted_batch_indices_ptr,  //  batch inverse index

    int32_t *__restrict__ save_unique_I12_ptr,  
    //int32_t *__restrict__ prefix_group_idx_ptr,  
    int32_t *__restrict__ lock_ptr,  
    int32_t *__restrict__ atomic_counter_ptr,
    
    value_type *__restrict__ intermediate_buffer_ptr,
    value_type *__restrict__ output_buffer_ptr 
    
) {
  __shared__ __align__(16) unsigned char smem_raw[forward_shared_mem_bytes];
  __shared__ int32_t s_load_unique_I12;
  __shared__ int32_t s_unique_count;
  __shared__ int32_t s_lock;

  unsigned char *smem_ptr = smem_raw;
  auto smem_alloc = [&](int64_t bytes) {
    void *p = smem_ptr;
    smem_ptr += ((bytes + 15) / 16) * 16; // 16B align
    return reinterpret_cast<value_type *>(p);
  };
  // if(threadIdx.x == 0){ //initialize
  //   __stcg(&save_unique_I12_ptr[blockIdx.x], 0);
  //   //__stcg(&prefix_group_idx_ptr[blockIdx.x], -1);
  //   __stcg(&lock_ptr[blockIdx.x], 0);
  //   __stcg(&atomic_counter_ptr[blockIdx.x], 0);
  // }
  // __syncthreads();
  int32_t bounded_prefix_chunk_size = min(prefix_chunk_size, (unique_length+gridDim.x-1)/gridDim.x);

  value_type *c_smem_ptr = smem_alloc(BLAS2::a_size * sizeof(value_type));
  value_type *a_smem_ptr = smem_alloc(pipe * BLAS1::a_size * sizeof(value_type));
  value_type *b_smem_ptr = smem_alloc(2 * BLAS1::b_size * sizeof(value_type));

  smem_ptr = smem_raw; // 초기화
  smem_alloc(BLAS2::a_size * sizeof(value_type));
  value_type *d_smem_ptr = smem_alloc(2 * BLAS2::b_size * sizeof(value_type));
  value_type *e_smem_ptr = smem_alloc(e_smem_vec_num * BLAS2::c_size * sizeof(value_type));

  constexpr auto tiled_A_layout = cute::make_layout(
    cute::make_shape(cute::Int<pipe>{}, cute::Int<q1>{}, cute::Int<r1_p>{}), 
    cute::make_stride(cute::Int<r1_p>{}, cute::Int<r1>{}, cute::Int<1>{}));
  constexpr auto ping_pong_B_layout = cute::make_layout(
    cute::make_shape(cute::Int<2>{}, cute::Int<r1_p>{}, cute::Int<q2*r2>{}), 
    cute::LayoutRight{});
  constexpr auto ping_pong_D_layout = cute::make_layout( 
    cute::make_shape(cute::Int<2>{}, cute::Int<r2>{}, cute::Int<q3>{}), 
    cute::LayoutRight{});
  constexpr auto sE_layout = cute::make_layout(
    cute::make_shape(cute::Int<e_smem_vec_num>{}, cute::Int<q1*q2>{}, cute::Int<q3>{}), 
    cute::LayoutRight{});

  auto tiled_sA = cublasdx::make_tensor(
    cute::make_smem_ptr(a_smem_ptr), 
    tiled_A_layout);
  auto ping_pong_sB = cublasdx::make_tensor(
    cute::make_smem_ptr(b_smem_ptr),
    ping_pong_B_layout);
  auto tiled_sC = cublasdx::make_tensor(
    cute::make_smem_ptr(c_smem_ptr),
    BLAS1::get_layout_smem_c());
  auto sC = cublasdx::make_tensor(
    cute::make_smem_ptr(c_smem_ptr),
    BLAS2::get_layout_smem_a());
  auto ping_pong_sD = cublasdx::make_tensor(
    cute::make_smem_ptr(d_smem_ptr),
    ping_pong_D_layout);
  auto sE = cublasdx::make_tensor(
    cute::make_smem_ptr(e_smem_ptr), 
    sE_layout);

  using alignment_blas1 = cublasdx::alignment_of<BLAS1>;
  using alignment_blas2 = cublasdx::alignment_of<BLAS2>;

  auto partitioner_1 = BLAS1().suggest_partitioner();
  

  int32_t prefix_group_length = (gridDim.x < num_prefixs) ? gridDim.x : num_prefixs;
  int32_t prefix_group_start_offset = blockIdx.x % prefix_group_length;
  int32_t prefix_group_stride = num_prefixs / prefix_group_length;
  int32_t prefix_group_stride_r = num_prefixs - prefix_group_length * prefix_group_stride;
  for(int32_t prefix_group_offset = prefix_group_start_offset; prefix_group_offset < prefix_group_start_offset+prefix_group_length; ++prefix_group_offset){
    int32_t prefix_group_idx = prefix_group_offset;
    if (prefix_group_offset >= prefix_group_length) prefix_group_idx -= prefix_group_length;
    int32_t prefix_start_offset = prefix_group_idx * prefix_group_stride;
    int32_t prefix_end_offset = prefix_group_stride + prefix_start_offset;
    if(prefix_group_idx < prefix_group_stride_r){
      prefix_start_offset += prefix_group_idx;
      prefix_end_offset +=  prefix_group_idx+1;
    } else {
      prefix_start_offset += prefix_group_stride_r;
      prefix_end_offset += prefix_group_stride_r;
    }
    //prefix_end_offset = min(prefix_end_offset, num_prefixs);

    int32_t unique_start_offset = unique_offsets_ptr[prefix_start_offset];
    int32_t unique_end_offset = unique_offsets_ptr[prefix_end_offset];

    int32_t unique_count_prev = 0;
    int32_t unique_count_total = unique_end_offset - unique_start_offset;
    // bool is_guest_block = prefix_group_idx != blockIdx.x;
    bool is_blocks_cooperated = prefix_group_idx != blockIdx.x;
    int32_t unique_I12_prev = -1; //
    int32_t unique_I3_prev = -1; //test
    //int32_t unique_I12_curr = prefix_start_offset;
    int32_t pp_D_flag = 0;
    auto ping_pong_sD_i = ping_pong_sD(0, cute::_, cute::_);
    while(true){
      __syncthreads(); // [FIX-5] all threads must have consumed s_unique_count (and broken out) before thread 0 overwrites it for the next chunk/group
      if(threadIdx.x == 0){
        s_unique_count = atomicAdd(&atomic_counter_ptr[prefix_group_idx], bounded_prefix_chunk_size);
      }
      __syncthreads();
      int32_t unique_count_curr = s_unique_count;
      if(unique_count_curr >= unique_count_total) break;
      if (!is_blocks_cooperated){
        is_blocks_cooperated = unique_count_prev != unique_count_curr;
        unique_count_prev = unique_count_curr;
      }
      
      int32_t unique_start_idx = unique_start_offset + unique_count_curr;
      int32_t unique_end_idx = min(unique_start_idx + bounded_prefix_chunk_size, unique_end_offset);
      if(is_blocks_cooperated) {
        if(threadIdx.x == 0){
          int32_t temp_lock = atomicExch(&lock_ptr[prefix_group_idx], 1);
          if(temp_lock==0) 
            s_load_unique_I12 = __ldcg(&save_unique_I12_ptr[prefix_group_idx]);
          s_lock = temp_lock;
        }
        __syncthreads();
        
        int32_t lock = s_lock;
        if(lock==0){ //(load_unique_I12>0)
          int32_t load_unique_I12 = s_load_unique_I12;
          int32_t unique_I12_curr = __ldg(&unique_I12_ptr[unique_start_idx]);
          //s_load_unique_I12 = __ldcg(&save_unique_I12_ptr[prefix_group_idx]);
          if(unique_I12_prev > load_unique_I12){ //save C, past_prefix_idx <= curr_prefix_idx
            // if(threadIdx.x == 0){
            //   printf("save hit\n");
            // }
            // __syncthreads();
            auto gC = make_gC(intermediate_buffer_ptr, prefix_group_idx);
            cublasdx::copy<BLAS2, alignment_blas2::a>(sC, gC);
            cublasdx::copy_wait();
            if(threadIdx.x == 0){ 
              __stcg(&save_unique_I12_ptr[prefix_group_idx], unique_I12_prev);
            }
            __syncthreads();
          }else if((unique_I12_curr == load_unique_I12) && (unique_I12_prev != unique_I12_curr)){ //load C
            // if(threadIdx.x == 0){
            //   printf("cache hit\n");
            // }
            // __syncthreads();
            unique_I12_prev = unique_I12_curr;
            auto gC = make_gC(intermediate_buffer_ptr, prefix_group_idx);
            cublasdx::copy<BLAS2, alignment_blas2::a>(gC, sC);
            cublasdx::copy_wait();
          }
          if(threadIdx.x == 0){ 
            __stcg(&lock_ptr[prefix_group_idx], 0);
          }
          __syncthreads();
        }
      }
      int32_t unique_I3 = __ldg(&unique_I3_ptr[unique_start_idx]);
      bool check_unique_I3_diff = unique_I3 != unique_I3_prev;
      for(int32_t unique_chunk_idx = unique_start_idx; unique_chunk_idx < unique_end_idx; unique_chunk_idx+=e_smem_vec_num) {
        // check intermediate
        int32_t unique_chunk_end = min(unique_chunk_idx + e_smem_vec_num, unique_end_idx);
        int32_t e_gmem_idx = unique_chunk_idx;
        for(int32_t unique_idx = unique_chunk_idx; unique_idx < unique_chunk_end; unique_idx++){
          int32_t unique_I12_curr = __ldg(&unique_I12_ptr[unique_idx]);
          
          bool check_unique_I12_diff = unique_I12_curr != unique_I12_prev;
          
          if(check_unique_I12_diff){
            if(unique_idx > e_gmem_idx){
              int32_t reduce_offset_start = __ldg(reduce_offsets_ptr + e_gmem_idx); // reduce_offset_end 계산 시 현재 청크 사이즈 반영
              int32_t reduce_offset_end = __ldg(reduce_offsets_ptr + unique_idx); // Reduce 루프도 current_chunk_size에 맞춰 동작
              for (int32_t smem_tid = threadIdx.x; smem_tid < (reduce_offset_end-reduce_offset_start)*vector_dim; smem_tid += blockDim.x) {
                int32_t smem_vid_q = smem_tid/vector_dim;
                int32_t smem_vid_r = smem_tid - smem_vid_q*vector_dim;
                int32_t gmem_vid = reduce_offset_start + smem_vid_q;
                int32_t reduce_unique_idx = __ldg(reduce_unique_indices_ptr + gmem_vid);
                int32_t sorted_batch_idx = __ldg(sorted_batch_indices_ptr + gmem_vid);
                int32_t smem_vid = reduce_unique_idx - e_gmem_idx;
                atomicAdd(output_buffer_ptr + vector_dim * sorted_batch_idx + smem_vid_r, e_smem_ptr[smem_vid * vector_dim + smem_vid_r]);
              }
              __syncthreads();
              e_gmem_idx = unique_idx;
            } 

            //unique_I12_curr++;
            unique_I12_prev = unique_I12_curr;
            int32_t unique_I1 = unique_I12_curr / p1_shape;
            int32_t unique_I2 = unique_I12_curr - (unique_I1 * p1_shape);
            
            //matmul C
            auto gA = make_gA(tt_core_1_ptr, unique_I1);
            auto gB = make_gB(tt_core_2_ptr, unique_I2);
            int pp_B_flag = 1;
            auto tiled_sA_i = tiled_sA(0, cute::_, cute::_);
            auto ping_pong_sB_i = ping_pong_sB(0, cute::_, cute::_);
            auto c_frag = partitioner_1.make_accumulator_fragment();
            cublasdx::clear(c_frag);
            cublasdx::copy<BLAS1, alignment_blas1::a>(gA, tiled_sA);
            cublasdx::copy_wait();
            cublasdx::copy<BLAS1, alignment_blas1::b>(gB(0, cute::_, cute::_), ping_pong_sB_i);
            #pragma unroll
            for (int pipe_stage_i = 1; pipe_stage_i < PIPE_STAGES; pipe_stage_i++) {
              cublasdx::copy_wait();
              cublasdx::copy<BLAS1, alignment_blas1::b>(gB(pipe_stage_i, cute::_, cute::_), ping_pong_sB(pp_B_flag, cute::_, cute::_));
              BLAS1().execute(tiled_sA_i, ping_pong_sB_i, c_frag);
              tiled_sA_i = tiled_sA(pipe_stage_i, cute::_, cute::_);
              ping_pong_sB_i = ping_pong_sB(pp_B_flag, cute::_, cute::_);
              pp_B_flag = pp_B_flag ^ 1;
            }
            cublasdx::copy_wait();
            BLAS1().execute(tiled_sA_i, ping_pong_sB_i, c_frag);
            cublasdx::copy_fragment<alignment_blas1::c>(c_frag, tiled_sC, partitioner_1);
            cublasdx::copy_wait();
          }
          
          if(check_unique_I12_diff || check_unique_I3_diff){
            check_unique_I3_diff = true;
            pp_D_flag = 0;
            auto gD = make_gD(tt_core_3_ptr, unique_I3);
            ping_pong_sD_i = ping_pong_sD(0, cute::_, cute::_);
            cublasdx::copy<BLAS2, alignment_blas2::b>(gD, ping_pong_sD_i);
            cublasdx::copy_wait();
          } 
          //matmul E
          if (unique_idx + 1 < unique_end_offset) {
            int32_t unique_I3_next = unique_I3_ptr[unique_idx + 1];
            if (unique_I3 != unique_I3_next) {
              unique_I3 = unique_I3_next;
              pp_D_flag = pp_D_flag ^ 1;
              auto gD = make_gD(tt_core_3_ptr, unique_I3_next);
              cublasdx::copy<BLAS2, alignment_blas2::b>(gD, ping_pong_sD(pp_D_flag, cute::_, cute::_));
            }
          }
          auto sE_i = sE(unique_idx - e_gmem_idx, cute::_, cute::_);
          BLAS2().execute(1.0f, sC, ping_pong_sD_i, 0.0f, sE_i);
          ping_pong_sD_i = ping_pong_sD(pp_D_flag, cute::_, cute::_);
          cublasdx::copy_wait();
          __syncthreads();
        }

        // reduce E
        int32_t reduce_offset_start = __ldg(reduce_offsets_ptr + e_gmem_idx); // reduce_offset_end 계산 시 현재 청크 사이즈 반영
        int32_t reduce_offset_end = __ldg(reduce_offsets_ptr + unique_chunk_end); // Reduce 루프도 current_chunk_size에 맞춰 동작
        for (int32_t smem_tid = threadIdx.x; smem_tid < (reduce_offset_end-reduce_offset_start)*vector_dim; smem_tid += blockDim.x) {
          int32_t smem_vid_q = smem_tid/vector_dim;
          int32_t smem_vid_r = smem_tid - smem_vid_q*vector_dim;
          int32_t gmem_vid = reduce_offset_start + smem_vid_q;
          int32_t reduce_unique_idx = __ldg(reduce_unique_indices_ptr + gmem_vid);
          int32_t sorted_batch_idx = __ldg(sorted_batch_indices_ptr + gmem_vid);
          int32_t smem_vid = reduce_unique_idx - e_gmem_idx;
          atomicAdd(output_buffer_ptr + vector_dim * sorted_batch_idx + smem_vid_r, e_smem_ptr[smem_vid * vector_dim + smem_vid_r]);
        }
        __syncthreads();
        // reduce E complete
      }
      unique_I3_prev = unique_I3;
    }
  }
}

// ---------------------------------------------------------
// [백워드 커널] Tensor Train 3D Embedding Backward 연산 커널
// E의 그래디언트(batched_gradient)를 받아들여 Chain Rule로 각 코어(D, B, A)의
// 기울기를 구합니다. Forward의 매커니즘을 동일하게 적용하되 A, B의
// 전치(Transpose) 행렬과 결합하여 grad_D, grad_B, grad_A를 산출하고 각각의
// 그래디언트 버퍼에 저장합니다.
// ---------------------------------------------------------
// using BLAS3 = //C.T = B.T * A.T
// using BLAS4 = // gC = gE * D.T
// using BLAS5 = // gD = C.T * gE
// using BLAS6 = // gA = gC * B.T
// using BLAS7 = // gB = A.T * gC

__global__ void
tt_lookup_3d_backward_kernel(  
    const int32_t num_prefixs,
    const int32_t unique_length,
    const int32_t p1_shape,
    
    const int32_t tt_slice_1_dim, 
    const int32_t tt_slice_2_dim, 
    const int32_t tt_slice_3_dim,
    
    value_type *__restrict__ grad_tt_core_12_ptr,
    value_type *__restrict__ grad_tt_core_3_ptr,

    value_type *__restrict__ tt_core_1_ptr,
    value_type *__restrict__ tt_core_2_ptr,
    value_type *__restrict__ tt_core_3_ptr,    
    
    const int32_t *__restrict__ unique_I12_ptr,
    const int32_t *__restrict__ unique_I3_ptr,
    
    const int32_t *__restrict__ unique_offsets_ptr,
    const int32_t *__restrict__ prefix_inverse_ptr,
    const int32_t *__restrict__ reduce_offsets_ptr,        //  unique offset
    const int32_t *__restrict__ reduce_unique_indices_ptr, //  unique reduce index
    const int32_t *__restrict__ sorted_batch_indices_ptr,  //  batch inverse index

    int32_t *__restrict__ save_unique_I12_ptr,  
    int32_t *__restrict__ lock_ptr,  
    int32_t *__restrict__ atomic_counter_ptr,
    
    value_type *__restrict__ intermediate_buffer_ptr,
    value_type *__restrict__ batch_gradient_ptr 
    
) {
  __shared__ __align__(16) unsigned char smem_raw[backward_shared_mem_bytes];
  __shared__ int32_t s_load_unique_I12;
  __shared__ int32_t s_unique_count;
  __shared__ int32_t s_lock;

  unsigned char *smem_ptr = smem_raw;
  auto smem_alloc = [&](int64_t bytes) {
    void *p = smem_ptr;
    smem_ptr += ((bytes + 15) / 16) * 16; // 16B align
    return reinterpret_cast<value_type *>(p);
  };
  // if(threadIdx.x == 0){ //initialize
  //   __stcg(&save_unique_I12_ptr[blockIdx.x], 0);
  //   //__stcg(&prefix_group_idx_ptr[blockIdx.x], -1);
  //   __stcg(&lock_ptr[blockIdx.x], 0);
  //   __stcg(&atomic_counter_ptr[blockIdx.x], 0);
  // }
  // __syncthreads();
  int32_t bounded_prefix_chunk_size = min(bw_prefix_chunk_size, (unique_length+gridDim.x-1)/gridDim.x);

  value_type *c_grad_smem_ptr = smem_alloc(BLAS2::a_size * sizeof(value_type));
  value_type *c_T_smem_ptr = smem_alloc(BLAS2::a_size * sizeof(value_type));
  value_type *a_smem_ptr = smem_alloc(pipe * BLAS1::a_size * sizeof(value_type));
  value_type *b_smem_ptr = smem_alloc(2 * BLAS1::b_size * sizeof(value_type));

  smem_ptr = smem_raw; // 초기화
  smem_alloc(BLAS2::a_size * sizeof(value_type) * 2);
  value_type *d_grad_smem_ptr = smem_alloc(BLAS2::b_size * sizeof(value_type));
  value_type *d_T_smem_ptr = smem_alloc(BLAS2::b_size * sizeof(value_type));
  value_type *e_grad_smem_ptr = smem_alloc(bw_e_smem_vec_num * BLAS2::c_size * sizeof(value_type));

  constexpr auto A_T_layout = cute::make_layout(
    cute::make_shape(cute::Int<r1_p*2>{}, cute::Int<q1>{}, cute::Int<pipe/2>{}), 
    cute::make_stride(cute::Int<1>{}, cute::Int<r1>{}, cute::Int<r1_p*2>{}));

  constexpr auto tiled_A_grad_layout = cute::make_layout(
    cute::make_shape(cute::Int<pipe>{}, cute::Int<q1>{}, cute::Int<r1_p>{}), 
    cute::make_stride(cute::Int<r1_p>{}, cute::Int<r1>{}, cute::Int<1>{}));

  constexpr auto tiled_A_T_layout = cute::make_layout(
    cute::make_shape(cute::Int<r1_p>{}, cute::Int<q1>{}, cute::Int<pipe>{}), 
    cute::make_stride(cute::Int<1>{}, cute::Int<r1>{}, cute::Int<r1_p>{}));

  constexpr auto B_grad_layout = cute::make_layout(
    cute::make_shape(cute::Int<2*r1_p>{}, cute::Int<r2*q2>{}), 
    cute::LayoutRight{});

  constexpr auto ping_pong_B_T_layout = cute::make_layout(
    cute::make_shape(cute::Int<r2*q2>{}, cute::Int<r1_p>{}, cute::Int<2>{}), 
    cute::LayoutLeft{});

  constexpr auto C_grad_1_layout = cute::make_layout(
    cute::make_shape(cute::Int<q1*q2>{}, cute::Int<r2>{}), 
    cute::LayoutRight{});

  constexpr auto C_grad_2_layout = cute::make_layout(
    cute::make_shape(cute::Int<q1>{}, cute::Int<q2*r2>{}), 
    cute::LayoutRight{});

  constexpr auto C_T_1_layout = cute::make_layout(
    cute::make_shape(cute::Int<r2*q2>{}, cute::Int<q1>{}), 
    cute::LayoutLeft{});

  constexpr auto C_T_2_layout = cute::make_layout(
    cute::make_shape(cute::Int<r2>{}, cute::Int<q1*q2>{}), 
    cute::LayoutLeft{});
    
  constexpr auto D_grad_layout = cute::make_layout( 
    cute::make_shape(cute::Int<r2>{}, cute::Int<q3>{}), 
    cute::LayoutRight{});

  constexpr auto D_T_layout = cute::make_layout( 
    cute::make_shape(cute::Int<q3>{}, cute::Int<r2>{}), 
    cute::LayoutLeft{});

  constexpr auto sE_grad_layout = cute::make_layout(
    cute::make_shape(cute::Int<bw_e_smem_vec_num>{}, cute::Int<q1*q2>{}, cute::Int<q3>{}), 
    cute::LayoutRight{});
  auto sA_T = cublasdx::make_tensor(cute::make_smem_ptr(a_smem_ptr), A_T_layout);
  auto tiled_sA_grad = cublasdx::make_tensor(cute::make_smem_ptr(a_smem_ptr), tiled_A_grad_layout);
  auto tiled_sA_T = cublasdx::make_tensor(cute::make_smem_ptr(a_smem_ptr), tiled_A_T_layout);
  auto sB_grad = cublasdx::make_tensor(cute::make_smem_ptr(b_smem_ptr), B_grad_layout);
  auto ping_pong_sB_T = cublasdx::make_tensor(cute::make_smem_ptr(b_smem_ptr), ping_pong_B_T_layout);
  // [FIX-1] same-shape (row-major) views of the B / D smem buffers, used only as cublasdx::copy destinations.
  // cublasdx::copy (cute::cooperative_copy) copies by *logical* index, so src/dst must share the same shape;
  // the transposed (col-major) views above are then used by the GEMMs on the identical memory.
  constexpr auto ping_pong_B_rm_layout = cute::make_layout(
    cute::make_shape(cute::Int<2>{}, cute::Int<r1_p>{}, cute::Int<q2*r2>{}),
    cute::LayoutRight{});
  auto ping_pong_sB_rm = cublasdx::make_tensor(cute::make_smem_ptr(b_smem_ptr), ping_pong_B_rm_layout);
  
  auto sC_grad_1 = cublasdx::make_tensor(cute::make_smem_ptr(c_grad_smem_ptr), C_grad_1_layout);
  auto sC_grad_2 = cublasdx::make_tensor(cute::make_smem_ptr(c_grad_smem_ptr), C_grad_2_layout);

  auto sC_T_1 = cublasdx::make_tensor(cute::make_smem_ptr(c_T_smem_ptr), C_T_1_layout);
  auto sC_T_2 = cublasdx::make_tensor(cute::make_smem_ptr(c_T_smem_ptr), C_T_2_layout);
  
  auto sD_grad = cublasdx::make_tensor(cute::make_smem_ptr(d_grad_smem_ptr), D_grad_layout);
  auto sD_T = cublasdx::make_tensor(cute::make_smem_ptr(d_T_smem_ptr), D_T_layout);
  auto sD_T_rm = cublasdx::make_tensor(cute::make_smem_ptr(d_T_smem_ptr), D_grad_layout); // [FIX-1] copy destination view
  
  auto sE_grad = cublasdx::make_tensor(cute::make_smem_ptr(e_grad_smem_ptr), sE_grad_layout);

  using alignment_blas3 = cublasdx::alignment_of<BLAS3>;
  using alignment_blas4 = cublasdx::alignment_of<BLAS4>;
  auto partitioner_3 = BLAS3().suggest_partitioner();
  auto partitioner_4 = BLAS4().suggest_partitioner();
  

  int32_t prefix_group_length = (gridDim.x < num_prefixs) ? gridDim.x : num_prefixs;
  int32_t prefix_group_start_offset = blockIdx.x % prefix_group_length;
  int32_t prefix_group_stride = num_prefixs / prefix_group_length;
  int32_t prefix_group_stride_r = num_prefixs - prefix_group_length * prefix_group_stride;
  for(int32_t prefix_group_offset = prefix_group_start_offset; prefix_group_offset < prefix_group_start_offset+prefix_group_length; ++prefix_group_offset){
    int32_t prefix_group_idx = prefix_group_offset;
    if (prefix_group_offset >= prefix_group_length) prefix_group_idx -= prefix_group_length;
    int32_t prefix_start_offset = prefix_group_idx * prefix_group_stride;
    int32_t prefix_end_offset = prefix_group_stride + prefix_start_offset;
    if(prefix_group_idx < prefix_group_stride_r){
      prefix_start_offset += prefix_group_idx;
      prefix_end_offset +=  prefix_group_idx+1;
    } else {
      prefix_start_offset += prefix_group_stride_r;
      prefix_end_offset += prefix_group_stride_r;
    }
    //prefix_end_offset = min(prefix_end_offset, num_prefixs);

    int32_t unique_start_offset = unique_offsets_ptr[prefix_start_offset];
    int32_t unique_end_offset = unique_offsets_ptr[prefix_end_offset];

    int32_t unique_count_prev = 0;
    int32_t unique_count_total = unique_end_offset - unique_start_offset;
    // bool is_guest_block = prefix_group_idx != blockIdx.x;
    bool is_blocks_cooperated = prefix_group_idx != blockIdx.x;
    int32_t unique_I12_prev = -1; //

    //int32_t unique_I3_prev = -1; //test
    //int32_t unique_I12_curr = prefix_start_offset;
    auto c_grad_frag = partitioner_4.make_accumulator_fragment();
    cublasdx::clear(c_grad_frag);
    while(true){
      __syncthreads(); // [FIX-5] all threads must have consumed s_unique_count (and broken out) before thread 0 overwrites it for the next chunk/group
      if(threadIdx.x == 0){
        s_unique_count = atomicAdd(&atomic_counter_ptr[prefix_group_idx], bounded_prefix_chunk_size);
      }
      __syncthreads();
      int32_t unique_count_curr = s_unique_count;
      if(unique_count_curr >= unique_count_total) break;
      if (!is_blocks_cooperated){
        is_blocks_cooperated = unique_count_prev != unique_count_curr;
        unique_count_prev = unique_count_curr;
      }
      
      int32_t unique_start_idx  = unique_start_offset + unique_count_curr;
      int32_t unique_end_idx = min(unique_start_idx + bounded_prefix_chunk_size, unique_end_offset);
      bool init_process = false;
      
      if(is_blocks_cooperated) {
        if(threadIdx.x == 0){
          int32_t temp_lock = atomicExch(&lock_ptr[prefix_group_idx], 1);
          if(temp_lock==0) 
            s_load_unique_I12 = __ldcg(&save_unique_I12_ptr[prefix_group_idx]);
          s_lock = temp_lock;
        }
        __syncthreads();
        int32_t lock = s_lock;
        if(lock==0){ //(load_unique_I12>0)
          __threadfence(); // [FIX-3] acquire: order the checkpoint reads after the lock/flag reads
          int32_t load_unique_I12 = s_load_unique_I12;
          int32_t unique_I12_curr = __ldg(&unique_I12_ptr[unique_start_idx]);
          //s_load_unique_I12 = __ldcg(&save_unique_I12_ptr[prefix_group_idx]);
          if(unique_I12_prev > load_unique_I12){ //save C, past_prefix_idx <= curr_prefix_idx
            // if(threadIdx.x == 0){
            //   printf("save hit\n");
            // }
            // __syncthreads();
            auto gC_T = make_gC_T(intermediate_buffer_ptr, prefix_group_idx);
            cublasdx::copy<BLAS3, alignment_blas3::c>(sC_T_2, gC_T);
            cublasdx::copy_wait();
            __threadfence(); // [FIX-3] release: checkpoint data visible device-wide before the flag
            __syncthreads();
            if(threadIdx.x == 0){ 
              __stcg(&save_unique_I12_ptr[prefix_group_idx], unique_I12_prev);
            }
            __syncthreads();
          }else if((unique_I12_curr == load_unique_I12) && (unique_I12_prev != unique_I12_curr)){ //load C
            // if(threadIdx.x == 0){
            //   printf("cache hit\n");
            // }
            // __syncthreads();
            unique_I12_prev = unique_I12_curr;
            auto gC_T = make_gC_T(intermediate_buffer_ptr, prefix_group_idx);
            cublasdx::copy<BLAS3, alignment_blas3::c>(gC_T, sC_T_2);
            cublasdx::copy_wait();
          }
          __threadfence(); // [FIX-3] release before unlocking
          __syncthreads();
          if(threadIdx.x == 0){ 
            __stcg(&lock_ptr[prefix_group_idx], 0);
          }
          __syncthreads();
        }
      }
      
      for(int32_t unique_chunk_idx = unique_start_idx; unique_chunk_idx < unique_end_idx; unique_chunk_idx+=bw_e_smem_vec_num) {
        int32_t e_gmem_idx = unique_chunk_idx;
        int32_t e_gmem_start_offset = unique_chunk_idx;
        int32_t unique_chunk_end = min(unique_chunk_idx + bw_e_smem_vec_num, unique_end_idx);
        for(int32_t unique_idx = unique_chunk_idx; unique_idx < unique_chunk_end; unique_idx++){
          
          int32_t unique_I12_curr = __ldg(unique_I12_ptr+unique_idx);
          bool check_unique_I12_diff = unique_I12_curr != unique_I12_prev;
          if(check_unique_I12_diff){
            if(unique_idx > unique_start_idx){ // 첫 번째 청크에서는 이전 unique_I12가 없으므로 캐시 적중 여부 확인이나 C 저장 과정을 생략
              // Process the previous unique_I12 value
              cublasdx::copy_fragment<alignment_blas4::c>(c_grad_frag, sC_grad_1, partitioner_4);
              cublasdx::copy_wait();
              cublasdx::clear(c_grad_frag);
              int32_t unique_I1_prev = unique_I12_prev / p1_shape;
              int32_t unique_I2_prev = unique_I12_prev - (unique_I1_prev * p1_shape);
              // A gradient
              auto gB = make_gB(tt_core_2_ptr, unique_I2_prev);
              int pp_B_flag = 1;
              auto tiled_sA_grad_i = tiled_sA_grad(0,cute::_, cute::_);
              auto ping_pong_sB_T_i = ping_pong_sB_T(cute::_, cute::_,0);
              cublasdx::copy<BLAS3, alignment_blas3::a>(gB(0, cute::_, cute::_), ping_pong_sB_rm(0, cute::_, cute::_));
              #pragma unroll
              for (int pipe_stage_i = 1; pipe_stage_i < PIPE_STAGES; pipe_stage_i++) {
                cublasdx::copy_wait();
                cublasdx::copy<BLAS3, alignment_blas3::a>(gB(pipe_stage_i, cute::_, cute::_), ping_pong_sB_rm(pp_B_flag, cute::_, cute::_));
                BLAS6().execute(1.0f, sC_grad_2, ping_pong_sB_T_i, 0.0f, tiled_sA_grad_i);
                tiled_sA_grad_i = tiled_sA_grad(pipe_stage_i, cute::_, cute::_);
                ping_pong_sB_T_i = ping_pong_sB_T(cute::_, cute::_,pp_B_flag);
                pp_B_flag = pp_B_flag ^ 1;
              }
              cublasdx::copy_wait();
              BLAS6().execute(1.0f, sC_grad_2, ping_pong_sB_T_i, 0.0f, tiled_sA_grad_i);
              __syncthreads();
              int32_t prefix_idx_prev = __ldg(prefix_inverse_ptr + unique_idx - 1); // unique_idx가 증가하기 전에 이전 prefix_idx를 가져와야 함
              int32_t grad_gmem_offset = (tt_slice_1_dim + tt_slice_2_dim) * prefix_idx_prev;
              for (int32_t smem_tid = threadIdx.x; smem_tid < tt_slice_1_dim; smem_tid += blockDim.x){
                atomicAdd(grad_tt_core_12_ptr + grad_gmem_offset + smem_tid, a_smem_ptr[smem_tid]);
              }
              __syncthreads();

              // B gradient
              constexpr int32_t partial_b_size = 2*r1_p*q2*r2;
              auto gA = make_gA(tt_core_1_ptr, unique_I1_prev);
              grad_gmem_offset = grad_gmem_offset + tt_slice_1_dim;
              cublasdx::copy<BLAS3, alignment_blas3::b>(gA, tiled_sA_grad);
              cublasdx::copy_wait();
              #pragma unroll
              for (int pipe_stage_i = 0; pipe_stage_i < PIPE_STAGES/2; pipe_stage_i++) {
                auto sA_T_i = sA_T(cute::_, cute::_,pipe_stage_i); 
                BLAS7().execute(1.0f, sA_T_i, sC_grad_2, 0.0f, sB_grad);
                __syncthreads();
                for (int32_t smem_tid = threadIdx.x; smem_tid < partial_b_size; smem_tid += blockDim.x){
                  
                  atomicAdd(grad_tt_core_12_ptr + grad_gmem_offset + partial_b_size * pipe_stage_i + smem_tid, b_smem_ptr[smem_tid]);
                }
                __syncthreads();
              }

            }

            //matmul C.T
            int32_t unique_I1 = unique_I12_curr / p1_shape;
            int32_t unique_I2 = unique_I12_curr - (unique_I1 * p1_shape);
            auto gA = make_gA(tt_core_1_ptr, unique_I1);
            auto gB = make_gB(tt_core_2_ptr, unique_I2);
            int pp_B_flag = 1;
            auto tiled_sA_T_i = tiled_sA_T(cute::_, cute::_,0);
            auto ping_pong_sB_T_i = ping_pong_sB_T(cute::_, cute::_,0);
            auto c_t_frag = partitioner_3.make_accumulator_fragment();
            cublasdx::clear(c_t_frag);
            cublasdx::copy<BLAS3, alignment_blas3::b>(gA, tiled_sA_grad);
            cublasdx::copy_wait();
            cublasdx::copy<BLAS3, alignment_blas3::a>(gB(0, cute::_, cute::_), ping_pong_sB_rm(0, cute::_, cute::_));
            #pragma unroll
            for (int pipe_stage_i = 1; pipe_stage_i < PIPE_STAGES; pipe_stage_i++) {
              cublasdx::copy_wait();
              cublasdx::copy<BLAS3, alignment_blas3::a>(gB(pipe_stage_i, cute::_, cute::_), ping_pong_sB_rm(pp_B_flag, cute::_, cute::_));
              BLAS3().execute(ping_pong_sB_T_i, tiled_sA_T_i, c_t_frag);
              tiled_sA_T_i = tiled_sA_T(cute::_, cute::_, pipe_stage_i);
              ping_pong_sB_T_i = ping_pong_sB_T(cute::_, cute::_,pp_B_flag);
              pp_B_flag = pp_B_flag ^ 1;
            }
            cublasdx::copy_wait();
            BLAS3().execute(ping_pong_sB_T_i, tiled_sA_T_i, c_t_frag);
            __syncthreads();
            cublasdx::copy_fragment<alignment_blas3::c>(c_t_frag, sC_T_1, partitioner_3);
            cublasdx::copy_wait();

            unique_I12_prev = unique_I12_curr;
          }
          if(e_gmem_idx == unique_idx){
            // aggregate E gradient
            // [FIX-2] the gE aggregation range must stop at the end of the prefix that contains e_gmem_idx.
            // The old running (prefix_idx, unique_bound) bookkeeping missed the case where a prefix ends exactly
            // at a sub-chunk boundary (unique_bound == unique_chunk_end): the next sub-chunk then aggregated an
            // empty range and every unique in it saw a zero gE.  Derive the bound directly instead.
            int32_t unique_prefix_bound = min(unique_chunk_end,
                __ldg(unique_offsets_ptr + __ldg(prefix_inverse_ptr + e_gmem_idx) + 1));
            int32_t reduce_offset_start = __ldg(reduce_offsets_ptr + e_gmem_idx); // reduce_offset_end 계산 시 현재 청크 사이즈 반영
            int32_t reduce_offset_end = __ldg(reduce_offsets_ptr + unique_prefix_bound); // Reduce 루프도 current_chunk_size에 맞춰 동작
            for (int32_t i = threadIdx.x; i < bw_e_smem_vec_num * vector_dim; i += blockDim.x) { // 초기화 - 다음 Reduce를 위해 공유 메모리에 있는 그래디언트 초기화
                e_grad_smem_ptr[i] = 0.0f;
            }
            __syncthreads();
            for (int32_t smem_tid = threadIdx.x; smem_tid < (reduce_offset_end-reduce_offset_start)*vector_dim; smem_tid += blockDim.x) {
              int32_t smem_vid_q = smem_tid/vector_dim;
              int32_t smem_vid_r = smem_tid - smem_vid_q*vector_dim;
              int32_t gmem_vid = reduce_offset_start + smem_vid_q;
              int32_t reduce_unique_idx = __ldg(reduce_unique_indices_ptr + gmem_vid);
              int32_t sorted_batch_idx = __ldg(sorted_batch_indices_ptr + gmem_vid);
              int32_t smem_vid = reduce_unique_idx - e_gmem_idx;
              atomicAdd(e_grad_smem_ptr + smem_vid * vector_dim + smem_vid_r, __ldg(batch_gradient_ptr + vector_dim * sorted_batch_idx + smem_vid_r));
            }
            __syncthreads();
            e_gmem_start_offset = e_gmem_idx;
            e_gmem_idx = unique_prefix_bound;
          }
          
          int32_t unique_I3 = __ldg(&unique_I3_ptr[unique_idx]);
          auto gD = make_gD(tt_core_3_ptr, unique_I3);
          cublasdx::copy<BLAS4, alignment_blas4::b>(gD, sD_T_rm);
          auto curr_sE_grad = sE_grad(unique_idx - e_gmem_start_offset, cute::_, cute::_);
          BLAS5().execute(1.0f, sC_T_2, curr_sE_grad, 0.0f, sD_grad);
          cublasdx::copy_wait();
          BLAS4().execute(curr_sE_grad, sD_T, c_grad_frag);
          __syncthreads();
          for (int32_t smem_tid = threadIdx.x; smem_tid < tt_slice_3_dim; smem_tid += blockDim.x){
            atomicAdd(grad_tt_core_3_ptr + unique_idx*tt_slice_3_dim + smem_tid, d_grad_smem_ptr[smem_tid]); //__stcg
          }
          __syncthreads(); 
        }
      }
      // Process the previous unique_I12 value
      cublasdx::copy_fragment<alignment_blas4::c>(c_grad_frag, sC_grad_1, partitioner_4);
      cublasdx::copy_wait();
      cublasdx::clear(c_grad_frag);
      int32_t unique_I1_prev = unique_I12_prev / p1_shape;
      int32_t unique_I2_prev = unique_I12_prev - (unique_I1_prev * p1_shape);
      // A gradient
      auto gB = make_gB(tt_core_2_ptr, unique_I2_prev);
      int pp_B_flag = 1;
      auto tiled_sA_grad_i = tiled_sA_grad(0,cute::_, cute::_);
      auto ping_pong_sB_T_i = ping_pong_sB_T(cute::_, cute::_,0);
      cublasdx::copy<BLAS3, alignment_blas3::a>(gB(0, cute::_, cute::_), ping_pong_sB_rm(0, cute::_, cute::_));
      #pragma unroll
      for (int pipe_stage_i = 1; pipe_stage_i < PIPE_STAGES; pipe_stage_i++) {
        cublasdx::copy_wait();
        cublasdx::copy<BLAS3, alignment_blas3::a>(gB(pipe_stage_i, cute::_, cute::_), ping_pong_sB_rm(pp_B_flag, cute::_, cute::_));
        BLAS6().execute(1.0f, sC_grad_2, ping_pong_sB_T_i, 0.0f, tiled_sA_grad_i);
        tiled_sA_grad_i = tiled_sA_grad(pipe_stage_i, cute::_, cute::_);
        ping_pong_sB_T_i = ping_pong_sB_T(cute::_, cute::_,pp_B_flag);
        pp_B_flag = pp_B_flag ^ 1;
      }
      cublasdx::copy_wait();
      BLAS6().execute(1.0f, sC_grad_2, ping_pong_sB_T_i, 0.0f, tiled_sA_grad_i);
      __syncthreads();
      int32_t prefix_idx_prev = __ldg(prefix_inverse_ptr + unique_end_idx - 1); // unique_idx가 증가하기 전에 이전 prefix_idx를 가져와야 함
      int32_t grad_gmem_offset = (tt_slice_1_dim + tt_slice_2_dim) * prefix_idx_prev;
      for (int32_t smem_tid = threadIdx.x; smem_tid < tt_slice_1_dim; smem_tid += blockDim.x){
        atomicAdd(grad_tt_core_12_ptr + grad_gmem_offset + smem_tid, a_smem_ptr[smem_tid]);
      }
      __syncthreads();

      // B gradient
      constexpr int32_t partial_b_size = 2*r1_p*q2*r2;
      auto gA = make_gA(tt_core_1_ptr, unique_I1_prev);
      grad_gmem_offset = grad_gmem_offset + tt_slice_1_dim;
      cublasdx::copy<BLAS3, alignment_blas3::b>(gA, tiled_sA_grad);
      cublasdx::copy_wait();
      #pragma unroll
      for (int pipe_stage_i = 0; pipe_stage_i < PIPE_STAGES/2; pipe_stage_i++) {
        auto sA_T_i = sA_T(cute::_, cute::_,pipe_stage_i); 
        BLAS7().execute(1.0f, sA_T_i, sC_grad_2, 0.0f, sB_grad);
        __syncthreads();
        for (int32_t smem_tid = threadIdx.x; smem_tid < partial_b_size; smem_tid += blockDim.x){
          
          atomicAdd(grad_tt_core_12_ptr + grad_gmem_offset + partial_b_size * pipe_stage_i + smem_tid, b_smem_ptr[smem_tid]);
        }
        __syncthreads();
      }
    }
  }
}

// ---------------------------------------------------------
// [SGD 최적화 커널] 모델 임베딩 테이블 파라미터 업데이트
// 백워드 커널에서 구한 각 코어별 그래디언트를 취합(Reduction/AtomicAdd)하고,
// 학습률(learning_rate)을 곱하여 최종 tt_core 값들을 직접 변경하여 모델을
// 학습시킵니다.
// ---------------------------------------------------------
__global__ void sgd_update_tt_core12_prefixwise(
    const value_type learning_rate,
    const int32_t num_prefixs,
    const int32_t p1_shape,
    const int32_t* __restrict__ unique_offsets_ptr,
    const int32_t* __restrict__ unique_I12_ptr,
    const value_type* __restrict__ grad_tt_core_12_ptr,
    value_type* __restrict__ tt_core_1_ptr,
    value_type* __restrict__ tt_core_2_ptr,
    const int32_t tt_slice_1_dim,
    const int32_t tt_slice_2_dim) {

  const int32_t tt_slice_12_dim = tt_slice_1_dim + tt_slice_2_dim;

  for (int32_t prefix_idx = blockIdx.x; prefix_idx < num_prefixs; prefix_idx += gridDim.x) {
    const int32_t head_unique_idx = __ldg(unique_offsets_ptr + prefix_idx);
    const int32_t unique_I12 = __ldg(unique_I12_ptr + head_unique_idx);

    const int32_t unique_I1 = unique_I12 / p1_shape;
    const int32_t unique_I2 = unique_I12 - (unique_I1 * p1_shape);

    const int32_t grad_offset = prefix_idx * tt_slice_12_dim;
    const int32_t I1_offset = unique_I1 * tt_slice_1_dim;
    const int32_t I2_offset = unique_I2 * tt_slice_2_dim;

    for (int32_t tid = threadIdx.x; tid < tt_slice_12_dim; tid += blockDim.x) {
      if (tid < tt_slice_1_dim) {
        const value_type grad = __ldg(grad_tt_core_12_ptr + grad_offset + tid);
        atomicAdd(&tt_core_1_ptr[I1_offset + tid], -learning_rate * grad);
      } else {
        const int32_t tid_offset = tid - tt_slice_1_dim;
        const value_type grad = __ldg(grad_tt_core_12_ptr + grad_offset + tid);
        atomicAdd(&tt_core_2_ptr[I2_offset + tid_offset], -learning_rate * grad);
      }
    }
  }
}

__global__ void sgd_update_tt_core3_uniquewise(
    const value_type learning_rate,
    const int32_t unique_num,
    const value_type* __restrict__ grad_tt_core_3_ptr,
    value_type* __restrict__ tt_core_3_ptr,
    const int32_t* __restrict__ unique_I3_ptr,
    const int32_t tt_slice_3_dim) {

  for (int32_t unique_idx = blockIdx.x; unique_idx < unique_num; unique_idx += gridDim.x) {
    const int32_t unique_I3 = __ldg(unique_I3_ptr + unique_idx);

    const int32_t grad_offset = unique_idx * tt_slice_3_dim;
    const int32_t I3_offset = unique_I3 * tt_slice_3_dim;

    for (int32_t tid = threadIdx.x; tid < tt_slice_3_dim; tid += blockDim.x) {
      const value_type grad = __ldg(grad_tt_core_3_ptr + grad_offset + tid);
      atomicAdd(&tt_core_3_ptr[I3_offset + tid], -learning_rate * grad);
    }
  }
}
// __global__ void sgd_gradient_update_fused(
//     const value_type learning_rate, 
//     const int32_t unique_num,
//     const int32_t p1_shape,
//     const int32_t *__restrict__ prefix_inverse_ptr,
//     const value_type *__restrict__ grad_tt_core_12_ptr,
//     const value_type *__restrict__ grad_tt_core_3_ptr,
//     value_type *__restrict__ tt_core_1_ptr,
//     value_type *__restrict__ tt_core_2_ptr,
//     value_type *__restrict__ tt_core_3_ptr,
//     const int32_t *__restrict__ unique_I12_ptr,
//     const int32_t *__restrict__ unique_I3_ptr,
//     const int32_t tt_slice_1_dim,
//     const int32_t tt_slice_2_dim,
//     const int32_t tt_slice_3_dim) {

//   int32_t unique_idx = blockIdx.x;
//   if (unique_idx >= unique_num) return;

//   int32_t unique_I12 = unique_I12_ptr[unique_idx];
//   int32_t unique_I3  = unique_I3_ptr[unique_idx];

//   int32_t unique_I1 = unique_I12 / p1_shape;
//   int32_t unique_I2 = unique_I12 - unique_I1 * p1_shape;

//   int32_t tt_slice_12_dim = tt_slice_1_dim + tt_slice_2_dim;
//   int32_t prefix_idx = prefix_inverse_ptr[unique_idx];

//   int32_t I12_grad_offset = prefix_idx * tt_slice_12_dim;
//   int32_t I3_grad_offset  = unique_idx * tt_slice_3_dim;

//   int32_t I1_offset = unique_I1 * tt_slice_1_dim;
//   int32_t I2_offset = unique_I2 * tt_slice_2_dim;
//   int32_t I3_offset = unique_I3 * tt_slice_3_dim;

//   bool is_prefix_head =
//       (unique_idx == 0) ||
//       (prefix_inverse_ptr[unique_idx] != prefix_inverse_ptr[unique_idx - 1]);

//   for (int32_t tid = threadIdx.x; tid < tt_slice_12_dim + tt_slice_3_dim; tid += blockDim.x) {
//     if (tid < tt_slice_1_dim) {
//       if (is_prefix_head) {
//         value_type grad = __ldg(grad_tt_core_12_ptr + I12_grad_offset + tid);
//         atomicAdd(&tt_core_1_ptr[I1_offset + tid], -learning_rate * grad);
//       }
//     } else if (tid < tt_slice_12_dim) {
//       if (is_prefix_head) {
//         int32_t tid_offset = tid - tt_slice_1_dim;
//         value_type grad = __ldg(grad_tt_core_12_ptr + I12_grad_offset + tid);
//         atomicAdd(&tt_core_2_ptr[I2_offset + tid_offset], -learning_rate * grad);
//       }
//     } else {
//       int32_t tid_offset = tid - tt_slice_12_dim;
//       value_type grad = __ldg(grad_tt_core_3_ptr + I3_grad_offset + tid_offset);
//       atomicAdd(&tt_core_3_ptr[I3_offset + tid_offset], -learning_rate * grad);
//     }
//   }
// }

std::tuple<int32_t, int32_t>set_l2_cache_limit_and_blockdim(int device_id) {

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, device_id);
  size_t l2_cache_size = prop.l2CacheSize;
  // 최대 3/4 수준까지만 Persisting 용도로 설정 가능 (아키텍처 스펙에 따라 다름)
  size_t persisting_limit = l2_cache_size * 3 / 4;
  // L2-capacity sensitivity: FLOWTT_L2_FRAC in [0,0.75] sets the persisting L2
  // budget as a fraction of total L2 (default 0 = disabled, preserves prior runs).
  double l2_frac = 0.0;
  if (const char *env = std::getenv("FLOWTT_L2_FRAC")) { l2_frac = atof(env); }
  if (l2_frac < 0.0) l2_frac = 0.0;
  if (l2_frac > 0.75) l2_frac = 0.75;
  size_t actual_limit = (size_t)(l2_cache_size * l2_frac);
  (void)persisting_limit;

  cudaOccupancyMaxPotentialBlockSize(
    &forward_griddim,
    &forward_blockdim,
    tt_lookup_3d_forward_kernel,
    forward_shared_mem_bytes+4*3,
    c_smem_size // c flag size
  );
  cudaOccupancyMaxPotentialBlockSize(
    &backward_griddim,
    &backward_blockdim,
    tt_lookup_3d_backward_kernel,
    backward_shared_mem_bytes+4*3, 
    c_smem_size // c flag size
  );
  cudaSetDevice(device_id);
  cudaError_t err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, actual_limit);
  if (err != cudaSuccess) {
    throw std::runtime_error(
        "Failed to set cudaLimitPersistingL2CacheSize. Error: " +
        std::string(cudaGetErrorString(err)));
  }

  std::cout << "[Device " << device_id << "] L2 Persisting Limit set to "
            << actual_limit / (1024.0 * 1024.0) << " MB" << std::endl;
  std::cout << "[Device " << device_id << "] " 
            << "Forward Block Dim: " << forward_blockdim
            << ", Forward Grid Dim: " << forward_griddim << std::endl;
  std::cout << "[Device " << device_id << "] "
            << "Backward Block Dim: " << backward_blockdim
            << ", Backward Grid Dim: " << backward_griddim << std::endl;
  int32_t max_griddim = max(forward_griddim, backward_griddim);
  //int32_t intermediate_buffer_max_size = max_griddim * c_smem_size;
  return std::make_tuple(max_griddim, c_smem_size);
}

class L2PersistingScopedWindow {
private:
  cudaStream_t stream_;

public:
  // [Hot Path] 매 커널 런칭 전 호출 (RAII 기반 속성 부여)
  L2PersistingScopedWindow(void *ptr, size_t size, cudaStream_t stream) {
    stream_ = stream;

    cudaStreamAttrValue window;
    window.accessPolicyWindow.base_ptr = ptr;
    window.accessPolicyWindow.num_bytes = size;
    window.accessPolicyWindow.hitRatio = 1.0f;
    window.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    window.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

    cudaError_t err = cudaStreamSetAttribute(
        stream_, cudaStreamAttributeAccessPolicyWindow, &window);
    if (err != cudaSuccess) {
      throw std::runtime_error("Failed to set Stream Attribute. Error: " +
                               std::string(cudaGetErrorString(err)));
    }
  }

  // [Hot Path] Scope 탈출 시 자동 호출 (속성 해제)
  ~L2PersistingScopedWindow() {
    cudaStreamAttrValue empty_window = {0};
    cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow,
                           &empty_window);
  }
};

void tt_lookup_forward_kernel(
  // value_type *__restrict__ test_unique_ptr,

  cudaStream_t stream,
  size_t intermediate_buffer_size,
  value_type *__restrict__ intermediate_buffer_ptr,

  const int32_t num_prefixs,
  const int32_t unique_length,
  const int32_t p1_shape,

  value_type *__restrict__ tt_core_1_ptr,
  value_type *__restrict__ tt_core_2_ptr,
  value_type *__restrict__ tt_core_3_ptr,    
                              
  const int32_t *__restrict__ unique_I12_ptr,
  const int32_t *__restrict__ unique_I3_ptr,
                              
  const int32_t *__restrict__ unique_offsets_ptr,
  const int32_t *__restrict__ reduce_offsets_ptr,        //  unique offset
  const int32_t *__restrict__ reduce_unique_indices_ptr, //  unique reduce index
  const int32_t *__restrict__ sorted_batch_indices_ptr,  //  batch inverse index

  int32_t *__restrict__ save_unique_I12_ptr,  
  int32_t *__restrict__ lock_ptr,  
  int32_t *__restrict__ atomic_counter_ptr,                              
  value_type *__restrict__ output_buffer_ptr 
) {
  // torch::Tensor global_prefix_idx_tensor = torch::zeros({1}, opts_i32);
  // int32_t *global_unique_I12_ptr = global_prefix_idx_tensor.data_ptr<int32_t>();
  L2PersistingScopedWindow l2_window(intermediate_buffer_ptr,
                                     intermediate_buffer_size, stream);
  
  tt_lookup_3d_forward_kernel<<<forward_griddim, forward_blockdim, 0, stream>>>(
      //test_unique_ptr,
      num_prefixs, unique_length, p1_shape, tt_core_1_ptr, tt_core_2_ptr, tt_core_3_ptr, 
      unique_I12_ptr, unique_I3_ptr, unique_offsets_ptr, reduce_offsets_ptr,
      reduce_unique_indices_ptr, sorted_batch_indices_ptr, save_unique_I12_ptr, 
      lock_ptr, atomic_counter_ptr, intermediate_buffer_ptr, output_buffer_ptr);
}

void tt_lookup_backward_kernel(
  cudaStream_t stream,
  size_t intermediate_buffer_size,
  value_type *__restrict__ intermediate_buffer_ptr,

  const int32_t num_prefixs,
  const int32_t unique_length,
  const int32_t p1_shape,

  const int32_t tt_slice_1_dim,
  const int32_t tt_slice_2_dim,
  const int32_t tt_slice_3_dim,

  value_type *__restrict__ batch_gradient_ptr,
  value_type *__restrict__ grad_tt_core_12_ptr,
  value_type *__restrict__ grad_tt_core_3_ptr,
  
  value_type *__restrict__ tt_core_1_ptr,
  value_type *__restrict__ tt_core_2_ptr,
  value_type *__restrict__ tt_core_3_ptr,    
  
  const int32_t *__restrict__ unique_I12_ptr,
  const int32_t *__restrict__ unique_I3_ptr,
  
  const int32_t *__restrict__ unique_offsets_ptr,
  const int32_t *__restrict__ prefix_inverse_ptr,
  const int32_t *__restrict__ reduce_offsets_ptr,        //  unique offset
  const int32_t *__restrict__ reduce_unique_indices_ptr, //  unique reduce index
  const int32_t *__restrict__ sorted_batch_indices_ptr,  //  batch inverse index

  int32_t *__restrict__ save_unique_I12_ptr,  
  int32_t *__restrict__ lock_ptr,  
  int32_t *__restrict__ atomic_counter_ptr,
  value_type learning_rate
) {

  // constexpr int threads_per_block = 256;
  //int blocks_per_grid = (unique_length + threads_per_block - 1) / threads_per_block;

  L2PersistingScopedWindow l2_window(intermediate_buffer_ptr,
                                     intermediate_buffer_size, stream);
  tt_lookup_3d_backward_kernel<<<backward_griddim, backward_blockdim, 0, stream>>>(
      num_prefixs, unique_length, p1_shape, tt_slice_1_dim, tt_slice_2_dim, tt_slice_3_dim,
      grad_tt_core_12_ptr, grad_tt_core_3_ptr, tt_core_1_ptr, tt_core_2_ptr, tt_core_3_ptr, 
      unique_I12_ptr, unique_I3_ptr, unique_offsets_ptr, prefix_inverse_ptr, reduce_offsets_ptr,
      reduce_unique_indices_ptr, sorted_batch_indices_ptr, save_unique_I12_ptr, 
      lock_ptr, atomic_counter_ptr, intermediate_buffer_ptr, batch_gradient_ptr);

  constexpr int update_threads = 256;
  const int update_blocks_12 = (num_prefixs > 0) ? ((num_prefixs < 256) ? num_prefixs : 256) : 0;
  const int update_blocks_3  = (unique_length > 0) ? ((unique_length < 256) ? unique_length : 256) : 0;

  if (num_prefixs > 0) {
    sgd_update_tt_core12_prefixwise<<<num_prefixs, update_threads, 0, stream>>>(
        learning_rate,
        num_prefixs,
        p1_shape,
        unique_offsets_ptr,
        unique_I12_ptr,
        grad_tt_core_12_ptr,
        tt_core_1_ptr,
        tt_core_2_ptr,
        tt_slice_1_dim,
        tt_slice_2_dim);
  }

  if (unique_length > 0) {
    sgd_update_tt_core3_uniquewise<<<unique_length, update_threads, 0, stream>>>(
        learning_rate,
        unique_length,
        grad_tt_core_3_ptr,
        tt_core_3_ptr,
        unique_I3_ptr,
        tt_slice_3_dim);
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    printf("CUDA Error: %s\n", cudaGetErrorString(err));
  }
  // sgd_gradient_update_fused<<<unique_length, threads_per_block, 0, stream>>>(
  //     learning_rate, unique_length, p1_shape,
  //     prefix_inverse_ptr,
  //     grad_tt_core_12_ptr, grad_tt_core_3_ptr, 
  //     tt_core_1_ptr, tt_core_2_ptr, tt_core_3_ptr, 
  //     unique_I12_ptr, unique_I3_ptr, 
  //     tt_slice_1_dim, tt_slice_2_dim, tt_slice_3_dim);


  // cudaError_t err = cudaGetLastError();
  // if (err != cudaSuccess) {
  //   printf("CUDA Error: %s\n", cudaGetErrorString(err));
  // }
}
__global__ void mark_flag_kernel(
    const int32_t *__restrict__ sorted_indices,
    const int32_t indices_length, int8_t *__restrict__ flags) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= indices_length)
    return;
  if (i == 0) {
    flags[i] = 1;
  } else {
    int32_t prev_sorted_idx = sorted_indices[i - 1];
    flags[i] = (sorted_indices[i] != prev_sorted_idx) ? 1 : 0;
  }
}
void mark_flag(const int32_t *__restrict__ sorted_indices,
                               const int32_t indices_length,
                               int8_t *__restrict__ flags) {

  const int threads = 256;
  const int blocks = (indices_length + threads - 1) / threads;
  mark_flag_kernel<<<blocks, threads>>>(
      sorted_indices, indices_length, flags);
}
__global__ void mixed_radix_and_mark_flag_kernel(
    const int32_t *__restrict__ unique_indices, const int32_t *p_shapes,
    const int32_t unique_length, int32_t *__restrict__ I12_ptr,
    int32_t *__restrict__ I3_ptr, int8_t *__restrict__ flags) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= unique_length)
    return;

  int32_t curr_unique_idx = unique_indices[i];
  int32_t curr_unique_val = curr_unique_idx / p_shapes[2];
  if (i == 0) {
    flags[i] = 1;
  } else {
    int32_t prev_unique_idx = unique_indices[i - 1];
    int32_t prev_group_val = prev_unique_idx / p_shapes[2];
    flags[i] = (curr_unique_val != prev_group_val) ? 1 : 0;
  }

  I12_ptr[i] = curr_unique_val;
  I3_ptr[i] = curr_unique_idx - (curr_unique_val * p_shapes[2]);
}
void mixed_radix_and_mark_flag(const int32_t *__restrict__ unique_indices,
                               const int32_t *p_shapes,
                               const int32_t unique_length,
                               int32_t *__restrict__ I12_ptr,
                               int32_t *__restrict__ I3_ptr,
                               int8_t *__restrict__ flags) {

  const int threads = 256;
  const int blocks = (unique_length + threads - 1) / threads;
  mixed_radix_and_mark_flag_kernel<<<blocks, threads>>>(
      unique_indices, p_shapes, unique_length, I12_ptr, I3_ptr, flags);
}
__global__ void
compute_batch_indices_kernel(int32_t batch_size,
                             const int64_t *__restrict__ offsets,
                             int32_t *__restrict__ batch_indices) {
  int32_t batch_idx = blockIdx.x * blockDim.y + threadIdx.y;
  if (batch_idx < batch_size) {
    int64_t colidx_start = offsets[batch_idx];
    int64_t colidx_end = offsets[batch_idx + 1];
    int32_t L = colidx_end - colidx_start;
    for (int32_t l = threadIdx.x; l < L; l += blockDim.x) {
      batch_indices[l + colidx_start] = batch_idx;
    }
  }
}
void compute_batch_indices(int32_t batch_size,
                           const int64_t *__restrict__ offsets,
                           int32_t *__restrict__ batch_indices) {
  constexpr int tx = 8;
  constexpr int ty = 32;

  compute_batch_indices_kernel<<<(batch_size + ty - 1) / ty, dim3(tx, ty)>>>(
      batch_size, offsets, batch_indices);
}