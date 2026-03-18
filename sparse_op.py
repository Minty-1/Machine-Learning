import numpy as np


class SparseMat(object):
    def __init__(self, dtype, shape):
        self.dtype = dtype
        self.shape = shape
        self.row = []
        self.col = []
        self.data = []

    def add(self, row, col, data):
        self.row.append(row)
        self.col.append(col)
        self.data.append(data)

    def get_col(self):
        return np.array(self.col)

    def get_row(self):
        return np.array(self.row)

    def get_data(self):
        return np.array(self.data)

    def to_tuple(self):
        """替代原来的 to_tfsp_matrix，返回纯 NumPy 元组"""
        indices = np.array([self.row, self.col]).T
        return (indices, np.array(self.data), self.shape)


def absorb_sp_mats(in_mats, depth):
    """
    将多个稀疏矩阵合并成一个巨大的对角稀疏矩阵
    输出：一个包含 (indices, data, shape) 元组的列表
    """
    sp_mats = []

    for d in range(depth):
        row_idx = []
        col_idx = []
        data = []
        total_shape = 0
        base = 0
        for m in in_mats:
            row_idx.append(m[d].get_row() + base)
            col_idx.append(m[d].get_col() + base)
            data.append(m[d].get_data())
            total_shape += m[d].shape[0]
            base += m[d].shape[0]

        row_idx = np.hstack(row_idx)
        col_idx = np.hstack(col_idx)
        data = np.hstack(data)

        indices = np.array([row_idx, col_idx]).T
        sp_mats.append((indices, data, (total_shape, total_shape)))

    return sp_mats


def expand_sp_mat(sp, exp_step):
    """
    输入 sp 现在是包含 (indices, data, shape) 的元组列表
    """
    extended_mat = []
    depth = len(sp)

    for d in range(depth):
        row_idx = []
        col_idx = []
        data = []
        total_shape_val = 0
        base = 0

        # 从元组中解包
        orig_indices, orig_values, orig_shape = sp[d]

        for i in range(exp_step):
            row_idx.append(orig_indices[:, 0] + base)
            col_idx.append(orig_indices[:, 1] + base)
            data.append(orig_values)
            total_shape_val += orig_shape[0]
            base += orig_shape[0]

        row_idx = np.hstack(row_idx)
        col_idx = np.hstack(col_idx)
        data = np.hstack(data)

        indices = np.array([row_idx, col_idx]).T
        extended_mat.append((indices, data, (total_shape_val, total_shape_val)))

    return extended_mat


def merge_and_extend_sp_mat(sp):
    """
    将一组相同形状的稀疏矩阵合并成巨大的对角矩阵
    """
    batch_size = len(sp)
    row_idx = []
    col_idx = []
    data = []

    # 假设第一个矩阵的形状作为基准
    orig_shape = sp[0][2]
    new_shape = (orig_shape[0] * batch_size, orig_shape[1] * batch_size)

    row_base = 0
    col_base = 0
    for b in range(batch_size):
        curr_indices, curr_values, curr_shape = sp[b]
        row_idx.append(curr_indices[:, 0] + row_base)
        col_idx.append(curr_indices[:, 1] + col_base)
        data.append(curr_values)
        row_base += curr_shape[0]
        col_base += curr_shape[1]

    row_idx = np.hstack(row_idx)
    col_idx = np.hstack(col_idx)
    data = np.hstack(data)

    indices = np.array([row_idx, col_idx]).T
    return (indices, data, new_shape)
