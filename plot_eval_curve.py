import os
import re
import torch
import matplotlib.pyplot as plt

# 导入你的核心组件
from param import args
from spark_env.env import Environment
from msg_passing_path import Postman
from pytorch_agent import DecimaPyTorchAgent


def main():
    print("=" * 50)
    print("🕵️‍♂️ 正在启动历史模型评估与绘图引擎...")
    print("=" * 50)

    model_dir = "./models/"
    if not os.path.exists(model_dir):
        print("❌ 找不到 models 文件夹！")
        return

    # 1. 搜集所有按周期保存的模型 (model_ep_xxx.pth)
    checkpoints = []
    for f in os.listdir(model_dir):
        match = re.search(r"model_ep_(\d+)\.pth", f)
        if match:
            checkpoints.append((int(match.group(1)), os.path.join(model_dir, f)))

    # 按 Epoch 顺序从小到大排好队
    checkpoints.sort(key=lambda x: x[0])

    if not checkpoints:
        print("⚠️ 没有找到周期存档文件 (model_ep_xxx.pth)，曲线可能画不出来了。")
        return

    # 2. 初始化考场和空大脑
    env = Environment()
    postman = Postman()
    agent = DecimaPyTorchAgent(
        node_input_dim=args.node_input_dim,
        job_input_dim=args.job_input_dim,
        hid_dims=args.hid_dims,
        output_dim=args.output_dim,
        max_depth=args.max_depth,
        num_exec_levels=len(args.executor_data_point),
        executor_levels=args.executor_data_point,
    ).cuda()
    agent.eval()  # 开启严格考试模式

    epochs = []
    eval_rewards = []

    # 3. 让每个历史模型依次进考场考试
    for ep, model_path in checkpoints:
        print(f"🔄 正在评估 Epoch {ep:04d} 的大脑...")
        agent.load_state_dict(torch.load(model_path))

        env.reset()
        obs = env.observe()
        done = False
        ep_reward = 0

        with torch.no_grad():
            while not done:
                node, use_exec, _ = agent.get_action(obs, postman)
                obs, reward, done = env.step(node, use_exec)
                ep_reward += reward

        epochs.append(ep)
        eval_rewards.append(ep_reward)
        print(f"   ↳ 考试成绩 (Reward): {ep_reward:.2f}")

    # 4. 把考试成绩画成顶会级别的学术折线图
    plt.figure(figsize=(10, 6), dpi=150)

    # 画出带有标记点的连线
    plt.plot(
        epochs,
        eval_rewards,
        marker="o",
        markersize=6,
        linestyle="-",
        linewidth=2.5,
        color="#d62728",
        label="Evaluation Reward",
    )

    plt.title("Model Evolution: RL Agent Evaluation Performance", fontsize=15, fontweight="bold", pad=15)
    plt.xlabel("Training Epochs (Checkpoints)", fontsize=12)
    plt.ylabel("Test Cumulative Reward (Penalty)", fontsize=12)

    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11)

    plt.tight_layout()
    save_path = "eval_curve_for_ppt.png"
    plt.savefig(save_path)
    print("\n✅ 绝地反击成功！")
    print(f"📊 高清学术评估曲线已生成并保存为: {save_path}")

    plt.show()


if __name__ == "__main__":
    main()
