"""
Compute the message passing path in O(num_total_nodes),
represent the path with sparse adjacency matrices (parent-
child pairs at each iteration) and frontier masks (aggregation
node points at each iteration)
"""

import numpy as np

from utils import OrderedSet
from sparse_op import *
from param import *


class Postman(object):
    def __init__(self):
        self.reset()

    def get_msg_path(self, job_dags):
        if len(self.job_dags) != len(job_dags):
            job_dags_changed = True
        else:
            job_dags_changed = not (all(i is j for (i, j) in zip(self.job_dags, job_dags)))

        if job_dags_changed:
            self.msg_mats, self.msg_masks = get_msg_path(job_dags)
            self.dag_summ_backward_map = get_dag_summ_backward_map(job_dags)
            self.running_dag_mat = get_running_dag_mat(job_dags)
            self.job_dags = OrderedSet(job_dags)

        return self.msg_mats, self.msg_masks, self.dag_summ_backward_map, self.running_dag_mat, job_dags_changed

    def reset(self):
        self.job_dags = OrderedSet()
        self.msg_mats = []
        self.msg_masks = []
        self.dag_summ_backward_map = None
        self.running_dag_mat = None


# --- get_msg_path, get_init_frontier, get_bottom_up_paths 保持原逻辑不变 ---
# 因为它们主要依赖 NumPy 和 sparse_op 处理逻辑


def get_msg_path(job_dags):
    msg_mats, msg_masks = [], []
    for job_dag in job_dags:
        msg_mat, msg_mask = get_bottom_up_paths(job_dag)
        msg_mats.append(msg_mat)
        msg_masks.append(msg_mask)
    if len(job_dags) > 0:
        msg_mats = absorb_sp_mats(msg_mats, args.max_depth)
        msg_masks = merge_masks(msg_masks)
    return msg_mats, msg_masks


def get_init_frontier(job_dag, depth):
    sources = set(job_dag.nodes)
    for d in range(depth):
        new_sources = set()
        for n in sources:
            if len(n.child_nodes) == 0:
                new_sources.add(n)
            else:
                new_sources.update(n.child_nodes)
        sources = new_sources
    frontier = sources
    return frontier


def get_bottom_up_paths(job_dag):
    num_nodes = job_dag.num_nodes
    msg_mats = []
    msg_masks = np.zeros([args.max_depth, num_nodes])
    frontier = get_init_frontier(job_dag, args.max_depth)
    msg_level = {}
    for n in frontier:
        msg_level[n] = 0
    for depth in range(args.max_depth):
        new_frontier = set()
        parent_visited = set()
        for n in frontier:
            for parent in n.parent_nodes:
                if parent not in parent_visited:
                    curr_level = 0
                    children_all_in_frontier = True
                    for child in parent.child_nodes:
                        if child not in frontier:
                            children_all_in_frontier = False
                            break
                        if msg_level[child] > curr_level:
                            curr_level = msg_level[child]
                    if children_all_in_frontier:
                        if parent not in msg_level or curr_level + 1 > msg_level[parent]:
                            new_frontier.add(parent)
                            msg_level[parent] = curr_level + 1
                    parent_visited.add(parent)
        if len(new_frontier) == 0:
            break
        sp_mat = SparseMat(dtype=np.float32, shape=(num_nodes, num_nodes))
        for n in new_frontier:
            for child in n.child_nodes:
                sp_mat.add(row=n.idx, col=child.idx, data=1)
            msg_masks[depth, n.idx] = 1
        msg_mats.append(sp_mat)
        for n in frontier:
            parents_all_in_frontier = True
            for p in n.parent_nodes:
                if not p in msg_level:
                    parents_all_in_frontier = False
                    break
            if not parents_all_in_frontier:
                new_frontier.add(n)
        frontier = new_frontier
    for _ in range(depth, args.max_depth):
        msg_mats.append(SparseMat(dtype=np.float32, shape=(num_nodes, num_nodes)))
    return msg_mats, msg_masks


def get_dag_summ_backward_map(job_dags):
    total_num_nodes = int(np.sum([job_dag.num_nodes for job_dag in job_dags]))
    dag_summ_backward_map = np.zeros([total_num_nodes, len(job_dags)])
    base = 0
    j_idx = 0
    for job_dag in job_dags:
        for node in job_dag.nodes:
            dag_summ_backward_map[base + node.idx, j_idx] = 1
        base += job_dag.num_nodes
        j_idx += 1
    # 修改：返回稀疏矩阵所需的三个要素，方便 convert_sparse_to_torch 使用
    indices = np.where(dag_summ_backward_map == 1)
    indices = np.vstack(indices).T
    values = np.ones(len(indices))
    shape = dag_summ_backward_map.shape
    return (indices, values, shape)


def get_running_dag_mat(job_dags):
    """
    修改：不再返回 tf.SparseTensorValue，返回通用的元组格式
    """
    row_idx, col_idx, data = [], [], []
    shape = (1, len(job_dags))
    for j_idx, job_dag in enumerate(job_dags):
        if not job_dag.completed:
            row_idx.append(0)
            col_idx.append(j_idx)
            data.append(1)
    indices = np.array([row_idx, col_idx]).T
    return (indices, data, shape)


def merge_masks(masks):
    merged_masks = []
    for d in range(args.max_depth):
        merged_mask = []
        for mask in masks:
            merged_mask.append(mask[d : d + 1, :].transpose())
        if len(merged_mask) > 0:
            merged_mask = np.vstack(merged_mask)
        merged_masks.append(merged_mask)
    return merged_masks


def get_unfinished_nodes_summ_mat(job_dags):
    """
    修改：不再返回 tf.SparseTensorValue，返回通用的元组格式
    """
    total_num_nodes = np.sum([job_dag.num_nodes for job_dag in job_dags])
    row_idx, col_idx, data = [], [], []
    shape = (len(job_dags), total_num_nodes)
    base = 0
    for j_idx, job_dag in enumerate(job_dags):
        for node in job_dag.nodes:
            if not node.tasks_all_done:
                row_idx.append(j_idx)
                col_idx.append(base + node.idx)
                data.append(1)
        base += job_dag.num_nodes
    indices = np.array([row_idx, col_idx]).T
    return (indices, data, shape)
