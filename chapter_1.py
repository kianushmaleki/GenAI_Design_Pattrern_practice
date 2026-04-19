import os
import pydantic_ai  # unused
import asyncio
import anthropic  # unused
from pydantic import BaseModel  # unused
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from dotenv import load_dotenv
from transformers import pipeline  # unused

from schema import AssistantResponse

load_dotenv()
MY_KEY = os.getenv("ANTHROPIC_API_KEY")
provider = AnthropicProvider(api_key=MY_KEY)
model = AnthropicModel('claude-sonnet-4-6', provider=provider)

# 2. Update result_type -> output_type
# In 2026, PydanticAI uses output_type for the generic response schema.
agent = Agent(model
              , model_settings={"temperature": 0.8}
              , output_type=AssistantResponse)

async def main():
    try:
        result = await agent.run("Hello, this is a test run?")
        print(f"Success! Response: {result.output.answer}")
        print(f"Confidence: {result.output.confidence}")
        
    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    asyncio.run(main())


print('-'*50)