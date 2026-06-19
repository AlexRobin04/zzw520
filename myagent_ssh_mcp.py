from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

# 1. 正确的 MCP 配置格式（适用于 langchain_mcp_adapters）
# MultiServerMCPClient 需要的是扁平的字典结构，每个服务器是一个键值对
mcp_config = {
    # 本地 Python MCP 服务器
    "math": {
        "transport": "stdio",
        "command": "python",
        "args": ["mcp_server.py"]
    },
    # 高德地图 MCP 服务器
    "amap-maps": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@amap/amap-maps-mcp-server"],
        "env": {
            "AMAP_MAPS_API_KEY": os.getenv("AMAP_MAPS_API_KEY"),
        }
    }
}

# 2. 创建 MCP 客户端
client = MultiServerMCPClient(mcp_config)
print("正在连接 MCP 服务器...")

# 3. client.get_tools() 会自动：
#   1. 调用所有服务器的 list_tools 接口
#   2. 将 MCP Tool Schema 转换为 LangChain StructuredTool
async def main():
    tools = await client.get_tools()
    print(f"成功加载 {len(tools)} 个工具: {[t.name for t in tools]}")
    
    # 4. 创建 Agent
    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0
    )

    # 直接将转换好的 tools 传给 create_agent
    agent = create_agent(llm, tools, system_prompt="你是会调用工具进行天气查询、地图查询、网页部署的智能助手")

    # 5. 运行 Agent
    print("\n--- 开始测试 Agent ---")

    # 6. 这里我们模拟一个请求（具体 prompt 取决于你的工具功能）
    query = "请帮我搜索查询一下长沙市今天的天气，并计算一下最大温差是多少度？"

    inputs = {"messages": [HumanMessage(content=query)]}

    async for chunk in agent.astream(inputs, stream_mode="values"):
        last_msg = chunk["messages"][-1]
        print(f"\n[{type(last_msg).__name__}]:")
        print(last_msg.content)

        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            print(f">>> 调用工具详情: {last_msg.tool_calls}")

# 运行异步主函数
asyncio.run(main())
