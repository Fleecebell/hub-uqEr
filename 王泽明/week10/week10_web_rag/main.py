import sys

from agent_loop import run_agent

if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or input("任务> ")
    print(run_agent(task))
