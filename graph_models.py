import torch
import torch.nn as nn


def build_mlp(input_dim, hid_dims, output_dim, act_fn=nn.LeakyReLU):
    """辅助函数：一键生成多层感知机 (MLP)"""
    layers = []
    curr_in = input_dim
    for hid in hid_dims:
        layers.append(nn.Linear(curr_in, hid))
        layers.append(act_fn())
        curr_in = hid
    layers.append(nn.Linear(curr_in, output_dim))
    return nn.Sequential(*layers)


class GraphCNN(nn.Module):
    """
    图卷积网络 (GCN)
    负责在 DAG 任务图的节点之间进行消息传递 (Message Passing)
    """

    def __init__(self, input_dim, hid_dims, output_dim, max_depth, act_fn=nn.LeakyReLU):
        super(GraphCNN, self).__init__()
        self.max_depth = max_depth

        # h: x -> x' (将原始特征升维)
        self.prep_mlp = build_mlp(input_dim, hid_dims, output_dim, act_fn)
        # f: x' -> e (处理节点发送前的信息)
        self.proc_mlp = build_mlp(output_dim, hid_dims, output_dim, act_fn)
        # g: e -> e (处理邻居聚合后的信息)
        self.agg_mlp = build_mlp(output_dim, hid_dims, output_dim, act_fn)

    def forward(self, x, adj_mats, masks):
        # 1. 初始特征映射
        x = self.prep_mlp(x)

        # 2. 迭代式消息传递
        for d in range(self.max_depth):
            y = self.proc_mlp(x)

            # 使用稀疏矩阵乘法沿着 DAG 传递信息 (GPU 加速核心)
            y = torch.sparse.mm(adj_mats[d], y)

            y = self.agg_mlp(y)

            # 乘以掩码，消除无效节点在 MLP 偏置项中产生的“伪影”
            y = y * masks[d]

            # 残差连接 (Residual Connection) 更新节点状态
            x = x + y

        return x


class GraphSNN(nn.Module):
    """
    图总结网络 (GSN)
    负责将局部的节点特征压缩成宏观的任务特征
    """

    def __init__(self, input_dim, hid_dims, output_dim, act_fn=nn.LeakyReLU):
        super(GraphSNN, self).__init__()

        self.dag_mlp = build_mlp(input_dim, hid_dims, output_dim, act_fn)
        self.global_mlp = build_mlp(output_dim, hid_dims, output_dim, act_fn)

    def forward(self, x, summ_mats):
        summaries = []

        # 第一层：DAG 级别总结 (提取单个任务图的特征)
        s_dag = self.dag_mlp(x)
        s_dag = torch.sparse.mm(summ_mats[0], s_dag)
        summaries.append(s_dag)

        # 第二层：全局总结 (提取整个集群的宏观状态)
        s_global = self.global_mlp(s_dag)
        s_global = torch.sparse.mm(summ_mats[1], s_global)
        summaries.append(s_global)

        return summaries
