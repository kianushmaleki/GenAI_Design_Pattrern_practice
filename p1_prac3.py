import os
import asyncio
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from dotenv import load_dotenv
from dataclasses import dataclass

load_dotenv()
my_key = os.getenv('ANTHROPIC_API_KEY')
provider = AnthropicProvider(api_key=my_key)
model = AnthropicModel('claude-sonnet-4-6', provider=provider)

@dataclass
class AgentResponse:
    mood: str
    reply: str

agent = Agent(
    model=model,
    output_type=AgentResponse,
    system_prompt="You are a poet who always responds in a poetic manner.",
    model_settings={
        "temperature": 1,
        "max_tokens": 1024,
        "stop_sequences": ["END"],
        "timeout": 30,
        #"thinking": "low",
        #"anthropic_thinking": {"type": "enabled", "budget_tokens": 1024},
        "presence_penalty": 0.5,
        "frequency_penalty": 0.5,
        "seed": 1
    }
    
)

async def tester(message: str):
    result = await agent.run(message)
    print(result)
    #print(result.__dict__)
    print('-'*50)

    mood = result.output.mood
    answer = result.output.reply
    print(f'The mood of the model is {mood}')
    print(answer)
    return result

asyncio.run(tester('write a sentence that ends with the word "banana".'))
print('='*50)



'''
Look into
@agent.system_prompt
def get_system_prompt():
    return "You are a selfish man who is obsessed with fruit."

    '''