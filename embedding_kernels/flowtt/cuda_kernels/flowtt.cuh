#pragma once

#include <vector>
#include <cuda_runtime.h>
#include <cstdint>
/*
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
*/
using value_type = float;

void tt_lookup_forward_kernel(
  //value_type *__restrict__ test_unique_ptr,
  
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
);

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
);

std::tuple<int32_t, int32_t> set_l2_cache_limit_and_blockdim(int device_id);

void compute_batch_indices(
  int32_t batch_size,
  const int64_t* __restrict__ offsets,
  int32_t* __restrict__ batch_indices);
void mark_flag(
    const int32_t *__restrict__ sorted_indices,
    const int32_t indices_length,
    int8_t *__restrict__ flags
);
void mixed_radix_and_mark_flag(
    const int32_t *__restrict__ unique_indices, const int32_t *p_shapes, const int32_t unique_length, 
    int32_t *__restrict__ I12_ptr, int32_t *__restrict__ I3_ptr, int8_t *__restrict__ flags);
