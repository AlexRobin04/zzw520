from load_chat_model import load_chat_model
import os
from dotenv import load_dotenv
load_dotenv()
def mymodel():
    return load_chat_model(
        model="deepseek-chat",
        provider="deepseek",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0,
    )

  