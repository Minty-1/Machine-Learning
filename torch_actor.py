import torch
import torch.nn as nn
import torch.nn.functional as F


class DecimaActor(nn.Module):
    def __init__(self, node_input_dim, job_input_dim, hid_dims, output_dim, num_exec_levels):
        super(DecimaActor, self).__init__()

        # 核心改进 1：用面向对象的 nn.Sequential 替代原代码冗长的 tf.fully_connected

        # --- Part A: 节点策略网络 (决定下一步选哪个 Node) ---
        # 输入维度 = node特征 + gcn输出 + 任务级summary + 全局summary
        node_merge_dim = node_input_dim + output_dim + output_dim + output_dim
        self.node_mlp = nn.Sequential(
            nn.Linear(node_merge_dim, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 8),
            nn.LeakyReLU(),
            nn.Linear(8, 1),  # 输出该节点的分数
        )

        # --- Part B: 任务并行度策略网络 (决定给这个 Job 分配多少 Executor) ---
        # 输入维度 = job特征 + 任务级summary + 全局summary + 展开的executor特征 (1维)
        job_merge_dim = job_input_dim + output_dim + output_dim + 1
        self.job_mlp = nn.Sequential(
            nn.Linear(job_merge_dim, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 8),
            nn.LeakyReLU(),
            nn.Linear(8, 1),  # 输出该限制条件的分数
        )

        self.num_exec_levels = num_exec_levels

    def forward(self, merged_node_features, merged_job_features, node_valid_mask, job_valid_mask):
        """
        前向传播：只要数据丢进来，GPU 瞬间算完
        """
        # --- 计算节点的 Action Probabilities ---
        node_scores = self.node_mlp(merged_node_features).squeeze(-1)  # 形状: [batch_size, num_nodes]

        # 核心改进 2：用 PyTorch 的 Mask 机制处理无效动作，告别 TF 的 10000.0 魔法数字
        # 将 mask 为 0 的地方变为极小值，这样 softmax 之后概率严格为 0
        node_scores = node_scores.masked_fill(node_valid_mask == 0, -1e9)
        node_act_probs = F.softmax(node_scores, dim=-1)

        # --- 计算 Job Executor 的 Action Probabilities ---
        job_scores = self.job_mlp(merged_job_features).squeeze(-1)
        job_scores = job_scores.masked_fill(job_valid_mask == 0, -1e9)

        # 将输出 reshape 成 [batch_size, num_jobs, num_exec_levels]
        batch_size = job_scores.size(0)
        job_scores = job_scores.view(batch_size, -1, self.num_exec_levels)
        job_act_probs = F.softmax(job_scores, dim=-1)

        return node_act_probs, job_act_probs
