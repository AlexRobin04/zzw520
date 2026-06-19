import os
import asyncio
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_mcp_adapters.client import MultiServerMCPClient

# 加载环境变量
load_dotenv(override=True)

# 内置搜索工具
search_tool = TavilySearch(max_results=5, topic="general")


async def _load_weather_tools():
    """通过 MCP 加载高德地图天气工具"""
    mcp_config = {
        "amap-maps": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@amap/amap-maps-mcp-server"],
            "env": {
                "AMAP_MAPS_API_KEY": os.getenv("AMAP_MAPS_API_KEY"),
            }
        }
    }
    client = MultiServerMCPClient(mcp_config)
    return await client.get_tools()


# 模块级加载：MCP 天气工具 + 搜索工具
weather_tools = asyncio.run(_load_weather_tools())
tools = [search_tool] + weather_tools

# 创建模型
model = ChatDeepSeek(model="deepseek-chat")

prompt = """
你是一名乐于助人的智能助手，擅长根据用户的问题选择合适的工具来查询信息并回答。

当用户的问题涉及**天气信息**时，你应优先调用`maps_weather`工具，查询用户指定城市的实时天气，并在回答中总结查询结果。

当用户的问题涉及**新闻、事件、实时动态**时，你应优先调用`search_tool`工具，检索相关的最新信息，并在回答中简要概述。

如果问题既包含天气又包含新闻，请先使用`maps_weather`查询天气，再使用`search_tool`查询新闻，最后将结果合并后回复用户。

所有回答应使用**简体中文**，条理清晰、简洁友好。
"""

# 创建图（langgraph dev 需要模块级 graph 变量）
graph = create_agent(
    model=model,
    tools=tools,
    system_prompt=prompt)
