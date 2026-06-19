import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
import json
import nest_asyncio
nest_asyncio.apply()

from agentscope.agent import Agent
from agentscope.message import TextBlock, UserMsg
from pydantic import BaseModel, Field
from typing import Literal
from my_agentScope_model.my_aSmodel import MyModel


class EmotionModel(BaseModel):
    emotion: Literal["happy", "sad", "angry", "Fear", "disgust", "surprise"] = Field(
        description="The emotion of the user")

my_model = MyModel()
agent = Agent(
    name="agent",
    system_prompt=(
        "你是一个情感分析师，负责分析出用户语句中的情感趋势。"
        "请只返回一个JSON对象，格式如下：{\"emotion\": \"happy|sad|angry|Fear|disgust|surprise\"}，"
        "不要输出其他任何内容。"
    ),
    model=my_model.model,
)

async def run():
    user_msg = UserMsg(name="user", content=[TextBlock(text="你有病吗")])
    # Step 1: Agent reasons and responds
    reply = await agent.reply(user_msg)
    # Step 2: Parse the agent's text output into structured model
    text = "".join(
        block.text for block in reply.content if isinstance(block, TextBlock)
    )
    result = EmotionModel.model_validate_json(text)
    print(result)

if __name__ == "__main__":
    asyncio.run(run())

