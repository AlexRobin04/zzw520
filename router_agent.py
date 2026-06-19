from create_agent_for_group import create_agent_for_group
from toolsRouter import classify_intent
from dotenv import load_dotenv
load_dotenv()

def router_agent(user_query: str):
    # 1. 识别意图
    intent = classify_intent(user_query)
    print(f"[Router] 检测到意图: {intent}")

    # 2. 创建对应子 Agent
    sub_agent = create_agent_for_group(intent)

    if sub_agent is None:
        return "无法为该问题找到合适的工具或 Agent。"

    # 3. 调用子 Agent 执行任务
    result = sub_agent.invoke({
        "messages": [{"role": "user", "content": user_query}]
    })

    return result
if __name__ == "__main__":

  # 7. 测试智能体
  queries = [
        "请帮我搜索一下今年Google最新的大模型版本的发布会",
        "帮我解析一下这个PDF：/root/files/contract.pdf",
        "执行一个SQL：select * from products limit 5",
        "计算 (17+3)*(8-1)",
        "查询北京的天气",
        "我的刀盾",
    ]

  for q in queries:

    print("\n====== 用户问题 ======")
    print(q)
    print("====== Agent 回复 ======")
    result = router_agent(q)
    if isinstance(result, dict) and "messages" in result:
        print(result["messages"][2])
    else:
        print(result)
    