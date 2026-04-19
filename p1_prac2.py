import os
import asyncio

from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import ModelSettings

from dotenv import load_dotenv
from dataclasses import dataclass

load_dotenv()

@dataclass
class AgentResponse:
    """The structured schema we want the AI to follow."""
    mood: str
    reply: str

def model_initialization() -> AnthropicModel:
    """Read the API key from the environment and return a configured AnthropicModel.

    Returns:
        AnthropicModel: An Anthropic model instance using 'claude-sonnet-4-6'.
    """
    my_key = os.getenv('ANTHROPIC_API_KEY')
    provider = AnthropicProvider(api_key=my_key)
    model = AnthropicModel('claude-sonnet-4-6', provider=provider)
    return model

def set_agent() -> Agent:
    """Build and return a PydanticAI Agent with the Anthropic model and default settings.

    Returns:
        Agent: A configured Agent instance with temperature set to 0.89.
    """
    model = model_initialization()
    agent = Agent(
        model,
        model_settings=ModelSettings(temperature=0.6),
        output_type=AgentResponse
    )
    return agent

async def get_response(message: str) -> AgentResponse:
    """Send a message to the agent and return its text response.

    Args:
        message (str): The user message to send to the agent.

    Returns:
        AgentResponse: Structured response containing mood and reply fields.
    """
    response = await set_agent().run(message)
    return response

def talker(message: str)->None:
    """Run the async agent pipeline synchronously and return the response text.

    Args:
        message (str): The user message to send to the agent.

    Returns:
        None
    """
    response = asyncio.run(get_response(message))
    mood = response.output.mood
    answer = response.output.reply
    print(f'The mood of the model is {mood}')
    print(answer)

my_message = 'sup?'

talker(my_message)

