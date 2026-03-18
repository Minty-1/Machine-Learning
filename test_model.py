import os
import torch

# 导入环境和依赖
from param import args
from spark_env.env import Environment
from msg_passing_path import Postman
from pytorch_agent import DecimaPyTorchAgent


def main():
    print("=" * 50)
    print("🚀 正在启动 4070 Super 满级大脑推理引擎...")
    print("=" * 50)

    # 1. 初始化环境与图路径导航仪
    env = Environment()
    postman = Postman()

    # 2. 实例化 Agent (参数必须和训练时一模一样)
    agent = DecimaPyTorchAgent(
        node_input_dim=args.node_input_dim,
        job_input_dim=args.job_input_dim,
        hid_dims=args.hid_dims,
        output_dim=args.output_dim,
        max_depth=args.max_depth,
        num_exec_levels=len(args.executor_data_point),
        executor_levels=args.executor_data_point,
    ).cuda()

    # 3. 🎯 核心：加载我们第 627 个 Epoch 存下来的最强权重
    model_path = "./models/best_decima.pth"
    if os.path.exists(model_path):
        print(f"📦 成功找到模型存档: {model_path}")
        agent.load_state_dict(torch.load(model_path))
    else:
        print("❌ 哎呀，没找到模型文件！请检查 ./models/ 目录下有没有 best_decima.pth")
        return

    # 开启测试模式 (这会关闭 Dropout 等训练专属特性，确保输出稳定)
    agent.eval()

    # 4. 运行一局完整的测试
    env.reset()
    obs = env.observe()
    done = False
    ep_reward = 0
    step_counter = 0

    print("\n🎬 --- 实战模拟开始 ---")

    while not done:
        step_counter += 1

        # 🎯 核心：推理时不需要计算和保存梯度，这样能极大节省 4070 Super 的显存并提速
        with torch.no_grad():
            # 我们只需要动作，不需要记录 log_prob，所以用 _ 忽略掉第三个返回值
            node, use_exec, _ = agent.get_action(obs, postman)

        obs, reward, done = env.step(node, use_exec)
        ep_reward += reward

        # 为了组会演示效果，我们把 AI 前 15 步的“神机妙算”打印出来
        if step_counter <= 15:
            if node is not None:
                print(
                    f"  ↳ 第 {step_counter:03d} 步 | AI 选中节点: {node.idx:3d} | 分配资源 (Executors): {use_exec:3d} | 获得奖励: {reward:6.2f}"
                )
            else:
                print(f"  ↳ 第 {step_counter:03d} 步 | AI 决定按兵不动，保留当前资源。")

    print("  ↳ ... (后续步数省略打印) ...")
    print("🎬 --- 实战模拟结束 ---")
    print("=" * 50)
    print(f"🏆 【终极战报】")
    print(f"⏱️ 调度总步数: {step_counter}")
    print(f"📈 累计总奖励: {ep_reward:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
