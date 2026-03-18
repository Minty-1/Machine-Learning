from param import args
from spark_env.env import Environment


def main():
    print("=" * 50)
    print("⚔️ 正在启动 'SJF (最短任务优先)' 终极对照组...")
    print("=" * 50)

    # 1. 初始化标准测试环境
    env = Environment()
    env.reset()
    obs = env.observe()

    done = False
    ep_reward = 0
    step_counter = 0

    print("\n🎬 --- SJF 模拟开始 ---")

    while not done:
        step_counter += 1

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

        # 3. 🧠 核心逻辑：最短任务优先 (Shortest Job First)
        if len(frontier_nodes) == 0:
            node = None
            use_exec = num_source_exec
        else:
            # 第一步：计算每个 Job 的“剩余总工作量”
            job_work_map = {}
            for job in job_dags:
                total_work = 0
                for n in job.nodes:
                    if n.num_tasks > n.next_task_idx:
                        # 剩余工作量 = 剩余未完成的任务数 * 单个任务的耗时
                        total_work += (n.num_tasks - n.next_task_idx) * n.tasks[-1].duration
                job_work_map[job] = total_work

            # 第二步：在当前可执行的节点(frontier_nodes)里，找所属 Job 剩余工作量最小的
            best_node = None
            min_job_work = float("inf")

            for n in frontier_nodes:
                j_work = job_work_map[n.job_dag]
                if j_work < min_job_work:
                    min_job_work = j_work
                    best_node = n

            node = best_node

            # 第三步：贪心分配资源
            use_exec = min(node.num_tasks - node.next_task_idx, num_source_exec)
            use_exec = max(0, int(use_exec))

        obs, reward, done = env.step(node, use_exec)
        ep_reward += reward

    print("🎬 --- SJF 模拟结束 ---")
    print("=" * 50)
    print(f"👑 【SJF 终极对照组战报】")
    print(f"⏱️ 调度总步数: {step_counter}")
    print(f"📉 累计总奖励: {ep_reward:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
