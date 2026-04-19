import os
import asyncio

from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from dotenv import load_dotenv
from dataclasses import dataclass


@dataclass
class InventoryItem:
    name: str = 'none'
    quantity: int = 0
    agerave_sales_per_weeek: float = 0.0
    price_per_unit: float = 0.0
    time_to_restock_in_days: int = 0


invent_list = [
    InventoryItem(name='apple', quantity=100, agerave_sales_per_weeek=12.4, price_per_unit=0.5, time_to_restock_in_days=7),
    InventoryItem(name='banana', quantity=200, agerave_sales_per_weeek=15.6, price_per_unit=0.3, time_to_restock_in_days=5)
]


load_dotenv()
my_key = os.getenv('ANTHROPIC_API_KEY')
provider = AnthropicProvider(api_key=my_key)
model = AnthropicModel('claude-sonnet-4-6', provider=provider)

agent = Agent(
    model=model,
    model_settings={"temperature": 0.1},
    system_prompt="You are an inventory management assistant."
)


async def talker(message):
    '''>'''
    result = await agent.run(message)
    return result

ans = asyncio.run(talker(f'What is the inventory status of the store? Here is what I have {invent_list}.'))
print(ans.output)