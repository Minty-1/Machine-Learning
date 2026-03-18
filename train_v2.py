import os
import torch
import torch.optim as optim
import numpy as np

# 1. 导入环境、参数和路径处理工具
from param import args
from spark_env.env import Environment
from msg_passing_path import Postman

# 2. 导入咱们重构好的现代化大脑
from pytorch_agent import DecimaPyTorchAgent


def main():
    print("=" * 50)
    print("🚀 正在启动现代化 PyTorch 训练引擎...")
    print(f"💻 硬件加速就绪: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 50)

    # --- 初始化组件 ---
    env = Environment()
    postman = Postman()  # 负责处理图路径的核心工具

    # 实例化 4070 Super 专属 Agent
    # 传入参数需对应：输入维度、隐藏层、输出、并行度梯度
    agent = DecimaPyTorchAgent(
        node_input_dim=args.node_input_dim,
        job_input_dim=args.job_input_dim,
        hid_dims=args.hid_dims,
        output_dim=args.output_dim,
        max_depth=args.max_depth,
        num_exec_levels=len(args.executor_data_point),
        executor_levels=args.executor_data_point,
    ).cuda()

    # 设置优化器 (Adam)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr)

    best_reward = -float("inf")  # 记录历史最高奖励，用来抓取“最强模型”
    model_save_path = "./models/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)

    # --- 核心训练循环 ---
    for ep in range(args.num_ep):
        env.reset()
        obs = env.observe()
        done = False

        ep_reward = 0
        step_counter = 0
        saved_log_probs = []  # 🧠 新增：用来存储每一步的“信心指数”

        while not done:
            step_counter += 1

            # 1. 决策并获取概率
            node, use_exec, log_prob = agent.get_action(obs, postman)
            saved_log_probs.append(log_prob)

            # 2. 执行动作
            obs, reward, done = env.step(node, use_exec)
            ep_reward += reward

        # --- 🏁 重点：在这里补齐 Loss 和 Backward ---

        # 3. 计算损失函数 (Policy Gradient)
        # 公式: Loss = - Σ (log_prob * Reward)
        # 奖励越高，Loss 越小(负数)，神经网络就会越往这个方向优化
        optimizer.zero_grad()  # 清空 4070 Super 的旧梯度

        # ✨ 改进 1：奖励归一化 (防止梯度爆炸)
        # 即使只是简单地除以 100，也能让 4070 Super 跑得更稳
        norm_reward = ep_reward / 100.0

        policy_loss = []
        for lp in saved_log_probs:
            # 💡 无论 lp 是什么形状，统一加上负号和奖励
            policy_loss.append(-lp * norm_reward)

        if len(policy_loss) > 0:
            # 🚀 修正：改用 cat 并在最后求和，它能处理 0 维和 1 维混合的情况
            # 或者先确保每个 lp 都是 1 维的
            total_loss = torch.cat([lp.view(-1) for lp in policy_loss]).sum()

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=1.0)
            optimizer.step()

        print(f"✅ Epoch {ep+1:03d} | Reward: {ep_reward:8.2f} | Loss: {total_loss.item():.4f}")

        if ep_reward > best_reward:
            best_reward = ep_reward
            save_name = os.path.join(model_save_path, "best_decima.pth")
            torch.save(agent.state_dict(), save_name)
            print(f"🌟 破纪录了！最高奖励更新为 {ep_reward:.2f}，模型已存档。")

        # 2. 每 100 个 Epoch 存一个阶段性备份，防止练废了没法回滚
        if (ep + 1) % 100 == 0:
            periodic_name = os.path.join(model_save_path, f"model_ep_{ep+1}.pth")
            torch.save(agent.state_dict(), periodic_name)
            print(f"📦 已完成阶段性备份：{periodic_name}")


if __name__ == "__main__":
    main()
