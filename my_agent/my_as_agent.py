import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from my_agentScope_model.my_aSmodel import MyModel

import asyncio
from agentscope.agent import Agent
from agentscope.message import Msg, TextBlock, UserMsg
from agentscope.tool import Toolkit, Bash
from agentscope.state import AgentState
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.event import (
    RequireUserConfirmEvent,
    UserConfirmResultEvent,
    ConfirmResult,
    ReplyEndEvent,
    TextBlockDeltaEvent,
)


async def create_react_agent(text: str) -> None:
    """Create a react agent with interactive terminal permission confirmation."""
    my_model = MyModel()
    toolkit = Toolkit(tools=[Bash()])
    agent = Agent(
        name="agent",
        system_prompt="You are a helpful assistant.",
        model=my_model.model,
        toolkit=toolkit,
    )

    msg = UserMsg(name="user", content=[TextBlock(text=text)])

    # Use reply_stream to handle permission prompts interactively
    inputs = msg
    while True:
        confirm_event = None
        async for event in agent.reply_stream(inputs):
            if isinstance(event, TextBlockDeltaEvent):
                print(event.delta, end="", flush=True)
            elif isinstance(event, RequireUserConfirmEvent):
                print("\n--- Permission Required ---")
                confirm_results = []
                for tc in event.tool_calls:
                    print(f"Tool: {tc.name}")
                    print(f"Input: {tc.input}")
                    answer = input("Allow? [Y/n]: ").strip().lower()
                    confirmed = answer != "n"
                    confirm_results.append(
                        ConfirmResult(confirmed=confirmed, tool_call=tc)
                    )
                confirm_event = UserConfirmResultEvent(
                    reply_id=event.reply_id,
                    confirm_results=confirm_results,
                )
            elif isinstance(event, ReplyEndEvent):
                print("\n--- Done ---")
                return

        # Feed confirmation back to the agent
        inputs = confirm_event
        if inputs is None:
            break


if __name__ == "__main__":
    text="run Hello world in Python"
    asyncio.run(create_react_agent(text))

