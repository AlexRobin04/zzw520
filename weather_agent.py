from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.tools import tool
from my_model import mymodel
from langchain.agents.middleware import dynamic_prompt
from typing import TypedDict, List
from langchain.tools import BaseTool
import os
import asyncio
from dotenv import load_dotenv
load_dotenv()


# ============ MCP 工具封装函数 ============
async def load_mcp_tools() -> List[BaseTool]:
    """
    封装 MCP 工具加载逻辑
    
    Returns:
        List[BaseTool]: 加载好的工具列表
    """
    print("正在连接 MCP 服务器...")
    
    # MCP 配置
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
    
    # 创建 MCP 客户端
    client = MultiServerMCPClient(mcp_config)
    
    # 加载工具
    tools = await client.get_tools()
    print(f"成功加载 {len(tools)} 个工具: {[t.name for t in tools]}")
    
    return tools


# ============ Agent 创建函数 ============
def create_static_agent(tools):
    """创建静态提示词的天气助手 Agent"""
    agent_static = create_agent(
        model=mymodel(),
        tools=tools,
        system_prompt=(
            "你是一个天气助手，回答不超过20字。\n"
            "调用工具时，严格按照以下格式：\n"
            "1. 使用 `maps_weather(city: str)` 获取天气；\n"
            "2. 仅返回天气结果，不解释过程。"
        ),
    )
    return agent_static


def create_dynamic_agent(tools):
    """创建动态提示词的天气助手 Agent"""
    
    class Context(TypedDict):
        user_role: str

    @dynamic_prompt
    def role_based_prompt(request):
        user_role = request.runtime.context.get("user_role", "user")
        if user_role == "expert":
            return "你是一个专业气象分析师，提供详细数据"
        elif user_role == "beginner":
            return "你是一个友善的导游，用简单语言解释"
        else:
            return "你是一个简洁的天气助手"

    agent_dynamic = create_agent(
        model=mymodel(),
        tools=tools,
        middleware=[role_based_prompt],
        context_schema=Context
    )
    return agent_dynamic


# ============ 主函数 ============
async def main():
    # 调用封装好的函数加载工具
    tools = await load_mcp_tools()
    
    # 创建 Agent
    agent_static = create_static_agent(tools)
    agent_dynamic = create_dynamic_agent(tools)

    print("\n=== 静态 System Prompt ===")
    response1 = await agent_static.ainvoke({
        "messages": [{"role": "user", "content": "长沙天气"}]
    })
    print(f"AI: {response1['messages'][-1].content}")
        
    print("\n=== 动态 System Prompt（专家角色）===")
    response2 = await agent_dynamic.ainvoke(
        {"messages": [{"role": "user", "content": "长沙天气"}]},
        context={"user_role": "expert"}
    )
    print(f"AI: {response2['messages'][-1].content}")

    print("\n=== 动态 System Prompt（新手角色）===")
    response3 = await agent_dynamic.ainvoke(
        {"messages": [{"role": "user", "content": "长沙天气"}]},
        context={"user_role": "beginner"}
    )
    print(f"AI: {response3['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
