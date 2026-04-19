import os
import asyncio

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider


from dotenv import load_dotenv

load_dotenv()


My_key = os.getenv('ANTHROPIC_API_KEY')
provider = AnthropicProvider(api_key=My_key)
model = AnthropicModel('claude-sonnet-4-6', provider=provider)

agent = Agent (model=model)

# get response
async def talker() -> str:
    result = await agent.run('sup babay?')
    return result


asyncio.run(talker())
print('-'*50)
