#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flowtt_unique_only.cuh"
#include <stdlib.h>
#include <torch/extension.h> // <ATen/ATen.h>는 보통 여기에 포함됨

// intermediate_buffer는 register_buffer 해야함

void tt_lookup_forward(
    //torch::Tensor test_unique_tensor,
    
    torch::Tensor intermediate_buffer,
    const int32_t p1_shape,
    std::vector<torch::Tensor> &tt_cores,
    const std::vector<torch::Tensor> &indices,
    const torch::Tensor unique_offsets, // inverse for 3D: I3, I2
    const torch::Tensor reduce_offsets,
    const torch::Tensor reduce_unique_indices,
    const torch::Tensor sorted_batch_indices, 
    torch::Tensor  save_unique_I12_ptr,
    torch::Tensor  lock,
    torch::Tensor  atomic_counter,
    torch::Tensor output_buffer
    // , torch::Tensor C_debug_tensor
    // , torch::Tensor B_debug_tensor
) { 
  int32_t num_prefixs = unique_offsets.size(0) - 1; // num_prefixs is number of runs
  int32_t unique_length = indices[0].size(0);
  save_unique_I12_ptr.fill_(-1);
  lock.zero_();
  atomic_counter.zero_();
  tt_lookup_forward_kernel(
      //test_unique_tensor.data_ptr<value_type>(),
      
      at::cuda::getCurrentCUDAStream().stream(), 
      intermediate_buffer.nbytes(),
      intermediate_buffer.data_ptr<value_type>(),

      num_prefixs,
      unique_length,
      p1_shape,
      tt_cores[0].data_ptr<value_type>(), 
      tt_cores[1].data_ptr<value_type>(),
      tt_cores[2].data_ptr<value_type>(), 
      
      indices[0].data_ptr<int32_t>(),
      indices[1].data_ptr<int32_t>(),

      unique_offsets.data_ptr<int32_t>(),
      reduce_offsets.data_ptr<int32_t>(),
      reduce_unique_indices.data_ptr<int32_t>(),
      sorted_batch_indices.data_ptr<int32_t>(),
      
      save_unique_I12_ptr.data_ptr<int32_t>(),
      lock.data_ptr<int32_t>(),
      atomic_counter.data_ptr<int32_t>(),
      output_buffer.data_ptr<value_type>()
    );
}

/*
void tt_lookup_forward(
    torch::Tensor intermediate_buffer,
    const std::vector<torch::Tensor> &tt_cores,
    const std::vector<torch::Tensor> &indices,
    const torch::Tensor gmem_offsets, // inverse for 3D: I3, I2
    const torch::Tensor reduce_offsets,
    const torch::Tensor reduce_unique_indices,
    const torch::Tensor sorted_batch_indices, torch::Tensor output_buffer
    // , torch::Tensor C_debug_tensor
    // , torch::Tensor B_debug_tensor
) {
  // int32_t unique_num = indices[0].size(0);
  int32_t num_tasks = gmem_offsets.size(0) - 1; // num_tasks is number of runs
  auto opts_i32 =
      torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  torch::Tensor L1_flag = torch::zeros({num_tasks}, opts_i32);
  torch::Tensor L2_counters = torch::zeros({num_tasks}, opts_i32);
  tt_lookup_forward_kernel(
      at::cuda::getCurrentCUDAStream().stream(), intermediate_buffer.nbytes(),
      intermediate_buffer.data_ptr<value_type>(), L1_flag.data_ptr<int32_t>(),
      L2_counters.data_ptr<int32_t>(), num_tasks,
      tt_cores[0].data_ptr<value_type>(), tt_cores[1].data_ptr<value_type>(),
      tt_cores[2].data_ptr<value_type>(), indices[0].data_ptr<int32_t>(),
      indices[1].data_ptr<int32_t>(), indices[2].data_ptr<int32_t>(),
      gmem_offsets.data_ptr<int32_t>(), reduce_offsets.data_ptr<int32_t>(),
      reduce_unique_indices.data_ptr<int32_t>(),
      sorted_batch_indices.data_ptr<int32_t>(),
      output_buffer.data_ptr<value_type>());
}
*/

void tt_lookup_backward(
    torch::Tensor intermediate_buffer,
    const int32_t p1_shape,
    
    const std::vector<int32_t> &tt_slices_dim,

    std::vector<torch::Tensor> &tt_cores,
    const std::vector<torch::Tensor> &indices,
    const torch::Tensor unique_offsets, // inverse for 3D: I3, I2
    const torch::Tensor flags,
    const torch::Tensor reduce_offsets,
    const torch::Tensor reduce_unique_indices,
    const torch::Tensor sorted_batch_indices, 
    torch::Tensor  save_unique_I12,
    torch::Tensor  lock,
    torch::Tensor  atomic_counter,
    torch::Tensor batch_gradient,
    value_type learning_rate
    // , torch::Tensor C_debug_tensor
    // , torch::Tensor B_debug_tensor
) {
  int32_t unique_length = indices[0].size(0); // unique_num passed explicitly now
  int32_t num_prefixs = unique_offsets.size(0) - 1;
  auto opts_f32 = tt_cores[0].options();

  torch::Tensor grad_tt_core_12_tensor =
      torch::zeros({num_prefixs, tt_slices_dim[0] + tt_slices_dim[1]}, opts_f32);
  torch::Tensor grad_tt_core_3_tensor =
      torch::zeros({unique_length, tt_slices_dim[2]}, opts_f32);
  auto prefix_flags = flags.clone();
  prefix_flags.slice(0, 0, 1).fill_(0);
  auto task_inverse = torch::cumsum(prefix_flags, 0, torch::kInt32);
  save_unique_I12.fill_(-1);
  lock.zero_();
  atomic_counter.zero_();
  tt_lookup_backward_kernel(
    at::cuda::getCurrentCUDAStream().stream(), 
    intermediate_buffer.nbytes(),
    intermediate_buffer.data_ptr<value_type>(),

    num_prefixs,
    unique_length,
    p1_shape,

    tt_slices_dim[0],
    tt_slices_dim[1],
    tt_slices_dim[2],

    batch_gradient.data_ptr<value_type>(),
    grad_tt_core_12_tensor.data_ptr<value_type>(),
    grad_tt_core_3_tensor.data_ptr<value_type>(),

    tt_cores[0].data_ptr<value_type>(),
    tt_cores[1].data_ptr<value_type>(), 
    tt_cores[2].data_ptr<value_type>(),
    
    indices[0].data_ptr<int32_t>(), indices[1].data_ptr<int32_t>(),
    
    unique_offsets.data_ptr<int32_t>(), 
    task_inverse.data_ptr<int32_t>(),
    reduce_offsets.data_ptr<int32_t>(),
    reduce_unique_indices.data_ptr<int32_t>(),
    sorted_batch_indices.data_ptr<int32_t>(),
    
    save_unique_I12.data_ptr<int32_t>(),
    lock.data_ptr<int32_t>(),
    atomic_counter.data_ptr<int32_t>(),
    learning_rate);
}

torch::Tensor offset_to_batch_indices(const torch::Tensor offsets,
                                      const torch::Tensor indices) {
  auto batch_indices = torch::empty_like(indices, torch::kInt32);
  int32_t batch_size = offsets.numel() - 1;
  compute_batch_indices(batch_size, offsets.data_ptr<int64_t>(),
                        batch_indices.data_ptr<int32_t>());
  return batch_indices;
}


// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
//            torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
// unique_mixed_radix(const torch::Tensor indices, const torch::Tensor p_shapes) {
//     c10::cuda::CUDAGuard device_guard(indices.device());

//     auto [sorted_indices, sorted_inverse] = torch::sort(indices);
//     //   auto [uniques_64t, temp1, counts_64t] =
//     //       torch::unique_consecutive(sorted_indices, false, true);
//     //   auto uniques = uniques_64t.to(torch::kInt32);
//     auto opts_i8 = torch::TensorOptions().device(indices.device()).dtype(torch::kInt8);
//     auto opts_i32 = torch::TensorOptions().device(indices.device()).dtype(torch::kInt32);
//     int32_t indices_length = indices.numel();
//     auto indices_rle_flags = torch::empty({indices_length}, opts_i8);
//     mark_flag(sorted_indices.data_ptr<int32_t>(), indices_length, indices_rle_flags.data_ptr<int8_t>());
//     auto nonzero_unique_indices = torch::nonzero(indices_rle_flags).squeeze(1);
//     auto uniques = sorted_indices.index({nonzero_unique_indices}).to(torch::kInt32);
//     auto reduce_offsets = torch::cat({nonzero_unique_indices.to(torch::kInt32), torch::tensor({indices_length}, opts_i32)});
//     indices_rle_flags[0] = 0;
//     auto reduce_unique_indices = indices_rle_flags.cumsum(0).to(torch::kInt32);

//     int32_t unique_length = uniques.numel();
//     auto I12_unique = torch::empty({unique_length}, opts_i32);
//     auto I3_unique = torch::empty({unique_length}, opts_i32);
//     auto unique_rle_flags = torch::empty({unique_length}, opts_i8);
//     mixed_radix_and_mark_flag(
//         uniques.data_ptr<int32_t>(), p_shapes.data_ptr<int32_t>(), unique_length,
//         I12_unique.data_ptr<int32_t>(),
//         I3_unique.data_ptr<int32_t>(), unique_rle_flags.data_ptr<int8_t>()
//         );

//     auto unique_offsets = torch::cat({torch::nonzero(unique_rle_flags).squeeze(1).to(torch::kInt32), torch::tensor({unique_length}, opts_i32)});
//     //flags[0] = 0;

//     // auto counts = counts_64t.to(torch::kInt32);
//     // auto reduce_offsets = torch::cat({torch::zeros({1}, counts.options()), counts.cumsum(0)}).to(torch::kInt32);
//     // auto reduce_unique_indices = torch::repeat_interleave( torch::arange(0, unique_length, counts.options()), counts);
//     return std::make_tuple(I12_unique, I3_unique, reduce_offsets, reduce_unique_indices, sorted_inverse, unique_offsets, unique_rle_flags);
// }

// std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
//            torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
// unique_mixed_radix(const torch::Tensor indices, const torch::Tensor p_shapes) {
//   c10::cuda::CUDAGuard device_guard(indices.device());
//   int32_t indices_length = indices.numel();
//   auto opts_i8 = torch::TensorOptions().device(indices.device()).dtype(torch::kInt8);
//   auto opts_i32 = torch::TensorOptions().device(indices.device()).dtype(torch::kInt32);
//   // const int threads = 256;
//   // const int blocks = (unique_length + threads - 1) / threads;
//   auto [sorted_indices, sorted_inverse] = torch::sort(indices);
  
//   auto indices_rle_flags = torch::zeros({indices_length}, opts_i8);
//   mark_flag(
//     sorted_indices.data_ptr<int32_t>(), 
//     indices_length,
//     indices_rle_flags.data_ptr<int8_t>()
//   );
//   auto nonzero_unique_indices = torch::nonzero(indices_rle_flags).squeeze(1);
//   auto reduce_offsets = torch::zeros({indices_length + 1}, opts_i32);
//   auto [uniques_64t, temp1, counts_64t] = 
//     torch::unique_consecutive(sorted_indices, false, true);
//   auto uniques = uniques_64t.to(torch::kInt32);
//   int32_t unique_length = uniques.numel();
//   auto I12_unique = torch::empty({unique_length}, opts_i32);
//   auto I3_unique = torch::empty({unique_length}, opts_i32);
  
//   auto flags = torch::empty({unique_length}, opts_i8);
//   mixed_radix_and_mark_flag(
//     uniques.data_ptr<int32_t>(), p_shapes.data_ptr<int32_t>(), unique_length,
//     I12_unique.data_ptr<int32_t>(),
//     I3_unique.data_ptr<int32_t>(), flags.data_ptr<int8_t>()
//   );

//   auto unique_offsets = torch::cat({torch::nonzero(flags).squeeze(1).to(torch::kInt32), torch::tensor({unique_length}, opts_i32)});
//   //flags[0] = 0;
  
//   auto counts = counts_64t.to(torch::kInt32);
//   auto reduce_offsets = torch::cat({torch::zeros({1}, counts.options()), counts.cumsum(0)}).to(torch::kInt32);
//   auto reduce_unique_indices = torch::repeat_interleave( torch::arange(0, unique_length, counts.options()), counts);
//   return std::make_tuple(I12_unique, I3_unique, reduce_offsets, reduce_unique_indices, sorted_inverse, unique_offsets, flags);
// }

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
unique_mixed_radix(const torch::Tensor indices, const torch::Tensor p_shapes) {
    c10::cuda::CUDAGuard device_guard(indices.device());

    auto opts_i8 = torch::TensorOptions().device(indices.device()).dtype(torch::kInt8);
    auto opts_i32 = torch::TensorOptions().device(indices.device()).dtype(torch::kInt32);

    // 1. 글로벌 정렬
    auto indices_i32 = indices.to(torch::kInt32);
    auto [sorted_indices, sorted_inverse] = torch::sort(indices_i32);
    int32_t indices_length = indices_i32.numel();

    // 2. RLE Flag 마킹
    auto indices_rle_flags = torch::empty({indices_length}, opts_i8);
    mark_flag(sorted_indices.data_ptr<int32_t>(), indices_length, indices_rle_flags.data_ptr<int8_t>());

    // 3. 인덱스 추출 (kLong 타입의 1D 인덱스 반환)
    auto nonzero_idx_long = torch::nonzero(indices_rle_flags).squeeze(1);
    auto nonzero_unique_indices = nonzero_idx_long.to(torch::kInt32);

    // 4. 단일 차원 특화 index_select() 사용
    auto uniques = torch::index_select(sorted_indices, 0, nonzero_idx_long);

    // 5. Host-Device 메모리 복사 제거를 위한 1D 스칼라 텐서 생성
    auto tail_value = torch::full({1}, indices_length, opts_i32);
    auto reduce_offsets = torch::cat({nonzero_unique_indices, tail_value}, 0);

    // 6. In-kernel Type Casting을 활용한 cumsum 및 비동기 In-place 값 변경
    // CPU 개입 없이 GPU 커널 단에서 0번째 인덱스를 0으로 덮어씀 (Host-Device Sync 방지)
    indices_rle_flags.slice(/*dim=*/0, /*start=*/0, /*end=*/1).fill_(0);
    auto reduce_unique_indices = torch::cumsum(indices_rle_flags, 0, torch::kInt32);

    // 7. Mixed Radix Kernel 처리
    // [주의] numel() 호출로 인한 동기화 1회 발생 지점
    int32_t unique_length = uniques.numel(); 
    auto I12_unique = torch::empty({unique_length}, opts_i32);
    auto I3_unique = torch::empty({unique_length}, opts_i32);
    auto unique_rle_flags = indices_rle_flags.slice(/*dim=*/0, /*start=*/0, /*end=*/unique_length);

    mixed_radix_and_mark_flag(
        uniques.data_ptr<int32_t>(), p_shapes.data_ptr<int32_t>(), unique_length,
        I12_unique.data_ptr<int32_t>(),
        I3_unique.data_ptr<int32_t>(), unique_rle_flags.data_ptr<int8_t>()
    );

    // 8. Unique Offsets 연산 최적화
    auto unique_nonzero = torch::arange(unique_length, opts_i32); //torch::nonzero(unique_rle_flags).squeeze(1).to(torch::kInt32);
    // 메모리 재할당을 피하기 위해 tail_value를 재사용하되, 비동기 디바이스 연산 사용
    tail_value.fill_(unique_length); 
    auto unique_offsets = torch::cat({unique_nonzero, tail_value}, 0);

    return std::make_tuple(I12_unique, I3_unique, reduce_offsets, reduce_unique_indices, sorted_inverse, unique_offsets, unique_rle_flags);
}
/*
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
unique_mixed_radix(const torch::Tensor indices, const torch::Tensor p_shapes,
                   int32_t max_len) {
  c10::cuda::CUDAGuard device_guard(indices.device());

  auto [sorted_indices, sorted_inverse] = torch::sort(indices);
  auto [uniques_64t, temp1, counts_64t] =
      torch::unique_consecutive(sorted_indices, false, true);
  auto uniques = uniques_64t.to(torch::kInt32);
  auto opts_i8 =
      torch::TensorOptions().device(indices.device()).dtype(torch::kInt8);

  int32_t unique_length = uniques.numel();

  auto I1_unique_consecutive = torch::empty_like(uniques, torch::kInt32);
  auto I2_unique_consecutive = torch::empty_like(uniques, torch::kInt32);
  auto I3_unique_consecutive = torch::empty_like(uniques, torch::kInt32);

  const int threads = 256;
  const int blocks = (unique_length + threads - 1) / threads;

  auto flags = torch::empty({unique_length + 1}, opts_i8);
  flags[unique_length] = 1;


//   auto starts_raw = torch::empty_like(uniques, torch::kInt32);
//   mark_run_starts_kernel<int32_t><<<blocks, threads>>>(
//         uniques.data_ptr<int32_t>(), p_shapes.data_ptr<int32_t>(),
//   unique_length, I1_unique_consecutive.data_ptr<int32_t>(),
//         I2_unique_consecutive.data_ptr<int32_t>(),
//         I3_unique_consecutive.data_ptr<int32_t>(),
//         starts_raw.data_ptr<int32_t>()
//     );
//   auto S = std::get<0>(torch::cummax(starts_raw, 0));
//   mark_chunk_flags_kernel<int32_t><<<blocks, threads>>>(S.data_ptr<int32_t>(),
//   unique_length, max_len, flags.data_ptr<int8_t>());
  mixed_radix_and_mark_flag(
      uniques.data_ptr<int32_t>(), p_shapes.data_ptr<int32_t>(), unique_length,
      I1_unique_consecutive.data_ptr<int32_t>(),
      I2_unique_consecutive.data_ptr<int32_t>(),
      I3_unique_consecutive.data_ptr<int32_t>(), flags.data_ptr<int8_t>());

  auto gmem_offsets = torch::nonzero(flags).squeeze(1).to(torch::kInt32);
  auto counts = counts_64t.to(torch::kInt32);
  auto reduce_offsets =
      torch::cat({torch::zeros({1}, counts.options()), counts.cumsum(0)})
          .to(torch::kInt32);
  auto reduce_unique_indices = torch::repeat_interleave(
      torch::arange(0, unique_length, counts.options()), counts);
  return std::make_tuple(I1_unique_consecutive, I2_unique_consecutive,
                         I3_unique_consecutive, reduce_offsets,
                         reduce_unique_indices, sorted_inverse, gmem_offsets);
}
*/
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_l2_limit", &set_l2_cache_limit_and_blockdim,
        "Set Device L2 Persisting Limit");
  m.def("tt_lookup_forward", &tt_lookup_forward, "tt_forward()");
  m.def("tt_lookup_backward", &tt_lookup_backward, "tt_backward()");
  m.def("unique_mixed_radix", &unique_mixed_radix, "unique_mixed_radix()");
  m.def("offset_to_batch_indices", &offset_to_batch_indices,
        "offset_to_batch_indices()");
}