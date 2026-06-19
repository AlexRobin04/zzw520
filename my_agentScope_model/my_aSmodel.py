from agentscope.message import UserMsg
import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from agentscope.credential import DashScopeCredential
from agentscope.model import DashScopeChatModel

load_dotenv(Path(__file__).parent / ".env")

class MyModel:
    def __init__(self):
        credential = DashScopeCredential(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
        )
        self.model = DashScopeChatModel(
            credential=credential,
            model="qwen-max",
            stream=False,
        )

    async def generate(self, message):
        res = await self.model(message)
        return res

if __name__ == "__main__":
    model = MyModel()
    messages = [UserMsg(name="user", content="你好")]
    res = asyncio.run(model.generate(messages))
    print(res)
