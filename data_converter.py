import torch
import numpy as np

# 自动探测你的 4070 Super！
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def convert_sparse_to_torch(sparse_data):
    """
    将原环境吐出的稀疏矩阵格式 (indices, values, shape)
    无缝转换为 PyTorch 稀疏张量，并送入 4070 Super 显存
    """
    if sparse_data is None:
        return None

    # 原代码的 indices 形状是 [N, 2]，PyTorch 要求转置为 [2, N]
    indices = torch.LongTensor(sparse_data[0]).t()
    values = torch.FloatTensor(sparse_data[1])
    shape = torch.Size(sparse_data[2])

    # 构造稀疏张量并传送到 GPU
    tensor = torch.sparse_coo_tensor(indices, values, shape, device=device)
    return tensor


def prepare_tensors(node_inputs, job_inputs, node_valid_mask, job_valid_mask, gcn_mats, gcn_masks, summ_mats):
    """
    将所有环境状态数据一键打包成 GPU 张量
    """
    # 1. 常规稠密矩阵转换 (节点特征、任务特征、有效动作掩码)
    t_node_inputs = torch.FloatTensor(node_inputs).to(device)
    t_job_inputs = torch.FloatTensor(job_inputs).to(device)

    t_node_valid_mask = torch.FloatTensor(node_valid_mask).to(device)
    t_job_valid_mask = torch.FloatTensor(job_valid_mask).to(device)

    # 2. 列表格式的稠密矩阵转换 (每层 GCN 的掩码)
    t_gcn_masks = [torch.FloatTensor(m).to(device) for m in gcn_masks]

    # 3. 稀疏矩阵转换 (图结构的邻接矩阵和总结矩阵，计算量最大的部分)
    t_gcn_mats = [convert_sparse_to_torch(mat) for mat in gcn_mats]
    t_summ_mats = [convert_sparse_to_torch(mat) for mat in summ_mats]

    return (t_node_inputs, t_job_inputs, t_node_valid_mask, t_job_valid_mask, t_gcn_mats, t_gcn_masks, t_summ_mats)
