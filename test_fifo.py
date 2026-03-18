from param import args
from spark_env.env import Environment


def main():
    print("=" * 50)
    print("⏳ 正在启动 'FIFO (先来先服务)' 对照组调度器...")
    print("=" * 50)

    # 1. 初始化标准测试环境
    env = Environment()
    env.reset()
    obs = env.observe()

    done = False
    ep_reward = 0
    step_counter = 0

    print("\n🎬 --- FIFO 模拟开始 ---")

    while not done:
        step_counter += 1

        # 2. 解包环境状态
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

        # 3. 🧠 核心逻辑：先来先服务
        if len(frontier_nodes) == 0:
            node = None
            use_exec = num_source_exec
        else:
            node_to_schedule = None

            # job_dags 列表在环境中默认是按任务到达的时间顺序排列的
            # 我们从最老的任务 (排在最前面的) 开始找
            for job in job_dags:
                # 看看这个老任务里，有没有哪些节点是当前可以执行的
                job_frontier_nodes = [n for n in frontier_nodes if n.job_dag == job]

                if len(job_frontier_nodes) > 0:
                    # 只要这个老任务还有活儿能干，就优先调度它的节点
                    node_to_schedule = job_frontier_nodes[0]
                    break

            # 保底逻辑（防止图结构异常）
            if node_to_schedule is None:
                node_to_schedule = list(frontier_nodes)[0]

            node = node_to_schedule

            # 资源分配：老任务要多少，只要系统有，就给多少（贪心分配）
            use_exec = min(node.num_tasks - node.next_task_idx, num_source_exec)
            use_exec = max(0, int(use_exec))

        # 4. 执行动作，步入下一帧
        obs, reward, done = env.step(node, use_exec)
        ep_reward += reward

    print("🎬 --- FIFO 模拟结束 ---")
    print("=" * 50)
    print(f"👴 【FIFO 传统对照组战报】")
    print(f"⏱️ 调度总步数: {step_counter}")
    print(f"📉 累计总奖励: {ep_reward:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
