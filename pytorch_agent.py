import torch
import torch.nn as nn
import numpy as np
import bisect  # 用于快速查找资源梯度
from graph_models import GraphCNN, GraphSNN
from torch_actor import DecimaActor
from data_converter import prepare_tensors, convert_sparse_to_torch, device

# 这里的导入确保能找到图总结工具
from msg_passing_path import get_unfinished_nodes_summ_mat


class DecimaPyTorchAgent(nn.Module):
    def __init__(
        self, node_input_dim, job_input_dim, hid_dims, output_dim, max_depth, num_exec_levels, executor_levels
    ):
        super(DecimaPyTorchAgent, self).__init__()
        self.node_input_dim = node_input_dim
        self.job_input_dim = job_input_dim
        self.output_dim = output_dim
        self.executor_levels = executor_levels

        # --- 神经网络架构 ---
        self.gcn = GraphCNN(node_input_dim, hid_dims, output_dim, max_depth)
        self.gsn = GraphSNN(node_input_dim + output_dim, hid_dims, output_dim)
        self.actor = DecimaActor(node_input_dim, job_input_dim, hid_dims, output_dim, num_exec_levels)

    def forward(
        self,
        t_node_inputs,
        t_job_inputs,
        t_node_valid_mask,
        t_job_valid_mask,
        t_gcn_mats,
        t_gcn_masks,
        t_summ_mats,
        t_dag_summ_backward_map,
    ):
        """
        4070 Super 全速推理引擎：
        实现从原始特征到图特征提取，再到动作概率输出的全链路计算
        """

        # --- 阶段 1: 提取局部节点特征 (GCN 消息传递) ---
        # gcn_outputs 形状: [num_nodes, output_dim]
        gcn_outputs = self.gcn(t_node_inputs, t_gcn_mats, t_gcn_masks)

        # --- 阶段 2: 提取宏观任务特征 (GSN 总结) ---
        # 拼接原始特征和 GCN 特征作为 GSN 输入
        gsn_inputs = torch.cat([t_node_inputs, gcn_outputs], dim=-1)
        gsn_summaries = self.gsn(gsn_inputs, t_summ_mats)

        gsn_dag_summary = gsn_summaries[0]  # [num_jobs, output_dim]
        gsn_global_summary = gsn_summaries[1]  # [1, output_dim]

        # --- 阶段 3: 特征对齐与广播 ---
        # 1. 将任务总结(DAG Summary)广播回每个所属的节点
        gsn_dag_summ_extend = torch.sparse.mm(t_dag_summ_backward_map, gsn_dag_summary)

        # 2. 将全局总结(Global Summary)广播给所有节点和任务
        num_nodes = t_node_inputs.size(0)
        num_jobs = t_job_inputs.size(0)
        gsn_global_summ_node = gsn_global_summary.expand(num_nodes, -1)
        gsn_global_summ_job = gsn_global_summary.expand(num_jobs, -1)

        # --- 阶段 4: 构造 Actor 输入 ---

        # (A) 节点特征拼接: 原始(5) + GCN(8) + DAG(8) + Global(8) = 29 维
        merged_node_features = torch.cat(
            [t_node_inputs, gcn_outputs, gsn_dag_summ_extend, gsn_global_summ_node], dim=-1
        )

        # (B) 任务特征扩张: 原始(3) + DAG(8) + Global(8) = 19 维
        # 这是之前报错的地方，我们需要把这 19 维扩展成 20 维！
        num_levels = len(self.executor_levels)

        # 基础特征 (19 维)
        base_job_features = torch.cat([t_job_inputs, gsn_dag_summary, gsn_global_summ_job], dim=-1)

        # 复制基础特征 [num_jobs, 19] -> [num_jobs, num_levels, 19]
        expanded_job_features = base_job_features.unsqueeze(1).repeat(1, num_levels, 1)

        # 准备第 20 维：候选的并行度数值 (归一化处理)
        exec_levels_tensor = torch.FloatTensor(self.executor_levels).to(t_node_inputs.device) / 50.0
        exec_levels_tensor = exec_levels_tensor.view(1, num_levels, 1).expand(num_jobs, -1, -1)

        # 强行合并成完美的 20 维输入: [num_jobs, num_levels, 20]
        merged_job_features = torch.cat([expanded_job_features, exec_levels_tensor], dim=-1)

        # --- 阶段 5: 输出调度概率 ---
        # 为适配 MLP，增加 Batch 维度并拉平 Job 维度
        return self.actor(
            merged_node_features.unsqueeze(0),  # [1, num_nodes, 29]
            merged_job_features.view(1, -1, 20),  # [1, num_jobs * num_levels, 20]
            t_node_valid_mask.unsqueeze(0),  # [1, num_nodes]
            t_job_valid_mask.unsqueeze(0),  # [1, num_jobs * num_levels]
        )

    def translate_state(self, obs):
        """
        [补全] 将环境观测值翻译为矩阵特征 (原 actor_agent.py 逻辑)
        """
        (
            job_dags,
            source_job,
            num_source_exec,
            frontier_nodes,
            executor_limits,
            exec_commit,
            moving_executors,
            action_map,
        ) = obs

        total_num_nodes = int(np.sum([job_dag.num_nodes for job_dag in job_dags]))
        node_inputs = np.zeros([total_num_nodes, self.node_input_dim])
        job_inputs = np.zeros([len(job_dags), self.job_input_dim])

        # 实时计算每个 Job 的资源占用 (exec_map)
        exec_map = {job_dag: len(job_dag.executors) for job_dag in job_dags}
        for node in moving_executors.moving_executors.values():
            exec_map[node.job_dag] += 1
        for s, nodes in exec_commit.commit.items():
            for n, count in nodes.items():
                if n is not None:
                    j = n.job_dag if hasattr(n, "job_dag") else n
                    if j in exec_map:
                        exec_map[j] += count

        # 提取 Job 特征
        for j_idx, job_dag in enumerate(job_dags):
            job_inputs[j_idx, 0] = exec_map[job_dag] / 20.0
            job_inputs[j_idx, 1] = 2 if job_dag is source_job else -2
            job_inputs[j_idx, 2] = num_source_exec / 20.0

        # 提取 Node 特征
        node_idx = 0
        for j_idx, job_dag in enumerate(job_dags):
            for node in job_dag.nodes:
                node_inputs[node_idx, :3] = job_inputs[j_idx, :3]
                node_inputs[node_idx, 3] = (node.num_tasks - node.next_task_idx) * node.tasks[-1].duration / 100000.0
                node_inputs[node_idx, 4] = (node.num_tasks - node.next_task_idx) / 200.0
                node_idx += 1

        return node_inputs, job_inputs, exec_map

    def get_valid_masks(self, job_dags, frontier_nodes, source_job, num_source_exec, exec_map, action_map):
        """
        [补全] 计算有效动作掩码 (原 actor_agent.py 逻辑)
        """
        num_levels = len(self.executor_levels)
        job_valid_mask = np.zeros([1, len(job_dags) * num_levels])
        job_valid_flags = {}

        for j_idx, job_dag in enumerate(job_dags):
            least_exec = (exec_map[job_dag] - num_source_exec + 1) if job_dag is source_job else (exec_map[job_dag] + 1)
            # 使用 bisect 快速找到第一个合法的资源梯度
            idx = bisect.bisect_left(self.executor_levels, least_exec)
            job_valid_flags[job_dag] = idx < num_levels
            if job_valid_flags[job_dag]:
                job_valid_mask[0, j_idx * num_levels + idx : (j_idx + 1) * num_levels] = 1

        total_nodes = int(np.sum([jd.num_nodes for jd in job_dags]))
        node_valid_mask = np.zeros([1, total_nodes])
        for node in frontier_nodes:
            if job_valid_flags.get(node.job_dag, False):
                node_valid_mask[0, action_map.inverse_map[node]] = 1

        return node_valid_mask, job_valid_mask

    def invoke_model(self, obs, postman, exec_map):
        """
        AI 的“思考”过程：现在会记录下每一步的信心指数 (log_prob)
        """
        # 1. 解包环境数据
        job_dags, source_job, num_source_exec, frontier_nodes, _, _, _, action_map = obs

        # 2. 提取特征 (确保你类里已经有了 translate_state 函数)
        node_inputs, job_inputs, _ = self.translate_state(obs)

        # 3. 获取图路径和有效动作掩码 (确保你类里已经有了 get_valid_masks 函数)
        gcn_mats, gcn_masks, dag_summ_backward_map, running_dag_mat, _ = postman.get_msg_path(job_dags)
        node_valid_mask, job_valid_mask = self.get_valid_masks(
            job_dags, frontier_nodes, source_job, num_source_exec, exec_map, action_map
        )

        # 4. 准备 Tensor 并送入 4070 Super
        summ_mats = get_unfinished_nodes_summ_mat(job_dags)
        (t_node_inputs, t_job_inputs, t_node_valid_mask, t_job_valid_mask, t_gcn_mats, t_gcn_masks, t_summ_mats) = (
            prepare_tensors(
                node_inputs,
                job_inputs,
                node_valid_mask,
                job_valid_mask,
                gcn_mats,
                gcn_masks,
                [summ_mats, running_dag_mat],
            )
        )
        t_dag_summ_backward_map = convert_sparse_to_torch(dag_summ_backward_map)

        # 🎯 小建议：训练时建议使用 self.train() 模式，虽然目前没加 Dropout 但这是好习惯
        self.train()

        # 5. 直接进行前向传播 (不使用 no_grad 以保留梯度)
        node_probs, job_probs = self.forward(
            t_node_inputs,
            t_job_inputs,
            t_node_valid_mask,
            t_job_valid_mask,
            t_gcn_mats,
            t_gcn_masks,
            t_summ_mats,
            t_dag_summ_backward_map,
        )

        # --- ✨ 重点：在这里插入采样和 log_prob 计算逻辑 ---

        # (A) 采样节点动作
        # 用 Categorical 包裹概率分布，它会自动处理屏蔽掉的(概率为0)无效动作
        node_dist = torch.distributions.Categorical(node_probs.squeeze(0))
        node_act_idx = node_dist.sample()  # 采样出一个动作索引
        log_prob_node = node_dist.log_prob(node_act_idx)  # 计算选这个动作的对数概率

        # (B) 采样资源分配动作 (针对选中的 Job)
        node_obj = action_map[node_act_idx.item()]
        job_idx = job_dags.index(node_obj.job_dag)

        # 获取对应 Job 的资源档位概率
        job_dist = torch.distributions.Categorical(job_probs.squeeze(0)[job_idx])
        job_act_idx = job_dist.sample()
        log_prob_job = job_dist.log_prob(job_act_idx)

        # (C) 汇总总的“信心指数”
        total_log_prob = log_prob_node + log_prob_job

        # 返回 3 个值 (索引, 索引, 信心指数)
        return node_act_idx.item(), job_act_idx.item(), total_log_prob

    def get_action(self, obs, postman):
        job_dags, source_job, num_source_exec, frontier_nodes, _, _, _, action_map = obs
        if len(frontier_nodes) == 0:
            return None, num_source_exec, torch.tensor(0.0).to(device)

        # 1. 完整计算当前资源占用情况 (exec_map)
        exec_map = {job_dag: len(job_dag.executors) for job_dag in job_dags}
        # 计入移动中的资源
        for node in obs[6].moving_executors.values():
            exec_map[node.job_dag] += 1
        # ... 其他承诺分配的资源统计 (简化复用自 translate_state)

        # 2. 🎯 修正：接收 invoke_model 传出的 log_prob
        node_idx, job_act_idx, log_prob = self.invoke_model(obs, postman, exec_map)
        node = action_map[node_idx]

        # 3. 资源换算逻辑
        if node.job_dag is source_job:
            agent_exec_act = self.executor_levels[job_act_idx] - exec_map[node.job_dag] + num_source_exec
        else:
            agent_exec_act = self.executor_levels[job_act_idx] - exec_map[node.job_dag]

        use_exec = min(node.num_tasks - node.next_task_idx, agent_exec_act, num_source_exec)
        return node, max(0, int(use_exec)), log_prob
