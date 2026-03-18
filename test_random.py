import random
from param import args
from spark_env.env import Environment


def main():
    print("=" * 50)
    print("🎲 正在启动 '纯随机' 对照组调度器 (Baseline)...")
    print("=" * 50)

    # 1. 初始化相同的环境 (不需要 PyTorch，不需要 Postman)
    env = Environment()
    env.reset()
    obs = env.observe()

    done = False
    ep_reward = 0
    step_counter = 0

    print("\n🎬 --- 纯随机模拟开始 ---")

    while not done:
        step_counter += 1

        # 2. 解包当前环境状态，拿到可选节点集合 (frontier_nodes)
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

        # 3. 🤡 核心逻辑：闭着眼睛瞎选
        if len(frontier_nodes) == 0:
            node = None
            use_exec = num_source_exec
        else:
            # 在所有可以执行的节点里，纯随机抽签一个
            node = random.choice(list(frontier_nodes))
            # 给它分配刚好能做完任务的资源，或者当前空闲的所有资源
            use_exec = min(node.num_tasks - node.next_task_idx, num_source_exec)
            use_exec = max(0, int(use_exec))

        # 4. 环境执行随机动作
        obs, reward, done = env.step(node, use_exec)
        ep_reward += reward

    print("🎬 --- 纯随机模拟结束 ---")
    print("=" * 50)
    print(f"🤡 【纯随机对照组战报】")
    print(f"⏱️ 调度总步数: {step_counter}")
    print(f"📉 累计总奖励: {ep_reward:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
