from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup  # type: ignore
from torchrec import KeyedTensor


def all_reduce(params, group=None, reduce_grads=False):
    for p in params:
        if isinstance(p, torch.nn.Parameter):
            if reduce_grads:
                assert p.grad is not None
                p = p.grad.data
            else:
                p = p.data
            dist.all_reduce(p, op=dist.ReduceOp.SUM, group=group)

def p2p_all_reduce(params, gard, group=None, reduce_grads=False):
    for p in params:
        if isinstance(p, torch.nn.Parameter):
            if reduce_grads:
                assert p.grad is not None
                p = p.grad.data
            else:
                p = p.data
            dist.all_reduce(p, op=dist.ReduceOp.SUM, group=group)

def p2p_embedding_all_to_all(
    group_size,
    rank,
    p2p,
    tensor_embeddings,
    global_keys_len
):
    #group_size = dist.get_world_size(group=group)
    #rank = dist.get_rank(group=group)
    """
    if (send)%2 == 1:
        first_op = dist.P2POp(dist.isend, input_a, send)
        second_op = dist.P2POp(dist.irecv, output, recv)
    else:
        first_op = dist.P2POp(dist.irecv, output, recv)
        second_op = dist.P2POp(dist.isend, input_a, send)
    dist.batch_isend_irecv([first_op,second_op])
    """
    
    
    global_batch_size = tensor_embeddings.shape[0]
    assert global_batch_size % group_size == 0

    num_local_keys = global_keys_len[rank]

    assert tensor_embeddings.shape[1] % num_local_keys == 0
    embedding_dim = tensor_embeddings.shape[1] // num_local_keys

    send_tensor = tensor_embeddings  # (B x f * d)

    recv_tensor = torch.empty((global_batch_size, global_keys_len[p2p] * embedding_dim), device=tensor_embeddings.device, dtype=tensor_embeddings.dtype)
    
    #if (send)%2 == 1:
    if p2p < rank:
        first_op = dist.P2POp(dist.isend, send_tensor, p2p)
        second_op = dist.P2POp(dist.irecv, recv_tensor, p2p)
    else:
        first_op = dist.P2POp(dist.irecv, recv_tensor, p2p)
        second_op = dist.P2POp(dist.isend, send_tensor, p2p)
    batch_wait = dist.batch_isend_irecv([first_op, second_op])
    #for w in batch_wait:
    #    w.wait()
    """
    #print(f"Rank[{rank}]: Send[{send}]:{send_tensor.shape}, Recv[{recv}]: {recv_tensor.shape}")
    #print(f"Rank[{rank}]: Local Keys Len:[{len(sharding_plan[rank])*embedding_dim}]")
    if (send)%2 == 1:
        dist.send(send_tensor, send)
        dist.recv(recv_tensor, recv)
    else:
        dist.recv(recv_tensor, recv)
        dist.send(send_tensor, send)
    """
    return recv_tensor, batch_wait

def p2p_grad_all_to_all(
    group_size,
    rank,
    p2p,
    tensor_embeddings,
    global_keys_len
):
    #group_size = dist.get_world_size(group=group)
    #rank = dist.get_rank(group=group)
    """
    if (send)%2 == 1:
        first_op = dist.P2POp(dist.isend, input_a, send)
        second_op = dist.P2POp(dist.irecv, output, recv)
    else:
        first_op = dist.P2POp(dist.irecv, output, recv)
        second_op = dist.P2POp(dist.isend, input_a, send)
    dist.batch_isend_irecv([first_op,second_op])
    """
    
    
    global_batch_size = tensor_embeddings.shape[0]
    assert global_batch_size % group_size == 0
    #assert keyed_embeddings.values().shape[1] % num_local_keys == 0
    embedding_dim = tensor_embeddings.shape[1] // global_keys_len[p2p]
    send_grad = tensor_embeddings  # (B x f * d)
    recv_grad = torch.empty((global_batch_size,global_keys_len[rank] * embedding_dim ), device=tensor_embeddings.device, dtype=tensor_embeddings.dtype)
    #print(f"Rank[{rank}]: Send[{send}]:{send_grad.shape}, Recv[{recv}]: {recv_grad.shape}")
    #print(f"Rank[{rank}]: Local Keys Len:[{len(sharding_plan[rank])*embedding_dim}]")
    
    if p2p < rank:
        first_op = dist.P2POp(dist.isend, send_grad, p2p)
        second_op = dist.P2POp(dist.irecv, recv_grad, p2p)
    else:
        first_op = dist.P2POp(dist.irecv, recv_grad, p2p)
        second_op = dist.P2POp(dist.isend, send_grad, p2p)
    batch_wait = dist.batch_isend_irecv([first_op, second_op])
    #for w in batch_wait:
    #    w.wait()
    """
    if (send)%2 == 1:
        dist.send(send_grad, send)
        dist.recv(recv_grad, recv)
    else:
        dist.recv(recv_grad, recv)
        dist.send(send_grad, send)
    
    output_keyed_embeddings = KeyedTensor(
        keys=sharding_plan[rank],
        length_per_key=[embedding_dim] * len(sharding_plan[rank]),
        values=recv_grad,
        key_dim=1,
    )
    return output_keyed_embeddings
    """
    return recv_grad, batch_wait

def table_wise_embedding_all_to_all(
    group: Optional[ProcessGroup],
    keyed_embeddings: KeyedTensor,
    sharding_plan: Dict[int, List[str]],
    check: bool = False,
    return_keyed_embeddings: bool = True,
):
    group_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)

    global_batch_size = keyed_embeddings.values().shape[0]
    assert global_batch_size % group_size == 0
    local_batch_size = global_batch_size // group_size

    num_local_keys = len(keyed_embeddings.keys())
    assert num_local_keys == len(
        sharding_plan[rank]
    ), f"{num_local_keys}, {sharding_plan[rank]}"

    assert keyed_embeddings.values().shape[1] % num_local_keys == 0
    embedding_dim = keyed_embeddings.values().shape[1] // num_local_keys

    a2a_input = keyed_embeddings.values()  # (B x f * d)
    a2a_input_list = list(a2a_input.chunk(group_size, dim=0))
    for t in a2a_input_list:  # check no copy
        assert t.untyped_storage().data_ptr() == a2a_input.untyped_storage().data_ptr()

    a2a_output_list = [
        torch.empty(
            local_batch_size,
            len(sharding_plan[r]) * embedding_dim,
            device=keyed_embeddings.values().device,
            dtype=keyed_embeddings.values().dtype,
        )
        for r in range(group_size)
    ]

    dist.all_to_all(
        a2a_output_list, a2a_input_list, group=group
    )  # all to all buffer size: b x f * d

    global_keys = [key for r in range(group_size) for key in sharding_plan[r]]
    output_embeddings = torch.cat(a2a_output_list, dim=1)  # (b x F * d)

    if check or return_keyed_embeddings:
        output_keyed_embeddings = KeyedTensor(
            keys=global_keys,
            length_per_key=[embedding_dim for _ in global_keys],
            values=output_embeddings,
            key_dim=1,
        )

        # Check result
        if check:
            for key in sharding_plan[rank]:
                start_ofs = rank * local_batch_size
                end_ofs = (rank + 1) * local_batch_size
                assert torch.allclose(
                    keyed_embeddings[key][start_ofs:end_ofs],
                    output_keyed_embeddings[key],
                ), f"key: {key}"
            print("all to all check pass.")

        if return_keyed_embeddings:
            return output_keyed_embeddings

    return output_embeddings


def table_wise_grads_all_to_all(
    group: Optional[ProcessGroup],
    keyed_grads: KeyedTensor,
    sharding_plan: Dict[int, List[str]],
    check: bool = False,
    return_keyed_embeddings: bool = True,
):
    group_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)

    local_keys = sharding_plan[rank]
    global_keys = [key for r in range(group_size) for key in sharding_plan[r]]

    local_batch_size = keyed_grads.values().shape[0]
    global_batch_size = local_batch_size * group_size

    num_global_keys = len(keyed_grads.keys())
    assert num_global_keys == len(global_keys), f"{num_global_keys}, {global_keys}"

    assert keyed_grads.values().shape[1] % num_global_keys == 0
    embedding_dim = keyed_grads.values().shape[1] // num_global_keys

    length_per_rank = [0] + [
        len(sharding_plan[r]) * embedding_dim for r in range(group_size)
    ]
    cumsum_length_per_rank = np.cumsum(length_per_rank)

    a2a_input = keyed_grads.values()  # (b x F * d)
    a2a_input_list = [  # (b x f * d)
        a2a_input[
            :, cumsum_length_per_rank[r] : cumsum_length_per_rank[r + 1]
        ].contiguous()
        for r in range(group_size)
    ]
    a2a_output = torch.empty(  # (B x f * d)
        global_batch_size,
        len(local_keys) * embedding_dim,
        device=a2a_input.device,
        dtype=a2a_input.dtype,
    )
    a2a_output_list = list(a2a_output.chunk(group_size, dim=0))  # (b x f * d)

    for t in a2a_output_list:  # check no copy
        assert t.untyped_storage().data_ptr() == a2a_output.untyped_storage().data_ptr()

    dist.all_to_all(
        a2a_output_list, a2a_input_list, group=group
    )  # all to all buffer size: b x f * d

    if check or return_keyed_embeddings:
        output_keyed_embeddings = KeyedTensor(
            keys=local_keys,
            length_per_key=[embedding_dim for _ in local_keys],
            values=a2a_output,
            key_dim=1,
        )

        # Check result
        if check:
            for key in sharding_plan[rank]:
                start_ofs = rank * local_batch_size
                end_ofs = (rank + 1) * local_batch_size
                assert torch.allclose(
                    keyed_grads[key],  # (b x d)
                    output_keyed_embeddings[key][start_ofs:end_ofs, :],  # (b x d)
                ), f"key: {key} mean1: {keyed_grads[key].mean()}, mean2: {output_keyed_embeddings[key][start_ofs:end_ofs, :].mean()}"
            print("all to all check pass(grads).")

        if return_keyed_embeddings:
            return output_keyed_embeddings

    return a2a_output

