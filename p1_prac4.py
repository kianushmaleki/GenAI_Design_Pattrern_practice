import os
import asyncio
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

# 1. Setup Environment
load_dotenv()
my_key = os.getenv('ANTHROPIC_API_KEY')
provider = AnthropicProvider(api_key=my_key)
model = AnthropicModel('claude-sonnet-4-6', provider=provider)

# 2. Define the Dependencies
class UserContext(BaseModel):
    # 'str | None' is the modern way to write Optional[str]
    # We set the default to None
    user_name: str | None = None # str | None is cleaner and more readable than Optional[str]
    obsession: str

# 3. Define the Structured Output
class AgentResponse(BaseModel):
    #The description inside a Field is actually sent to the LLM as part of its system instructions.
    mood: str = Field(description="The emotional state of the agent")
    reply: str = Field(description="The text response to the user")

# 4. Initialize the Agent
agent = Agent(
    model=model,
    deps_type=UserContext,
    output_type=AgentResponse,
    model_settings={"temperature": 0.8}
)

# 5. The Dynamic System Prompt with Logic for Optional Data
@agent.system_prompt
def build_personality(ctx: RunContext[UserContext]) -> str:
    # Logic to handle the Optional field
    greeting_target = ctx.deps.user_name if ctx.deps.user_name else "a total stranger"
    
    return (
        f"You are a grumpy, selfish man. "
        f"You are currently speaking to {greeting_target}. "
        f"You are obsessed with {ctx.deps.obsession} and will not share them."
    )

# 6. Execution Logic
async def main():
    # Example 1: With a name
    context_with_name = UserContext(user_name="Alice", obsession="shiny coins")
    
    # Example 2: Without a name (Testing the 'Optional' behavior)
    context_without_name = UserContext(obsession="blueberries")

    print("--- RUN 1: WITH NAME ---")
    result1 = await agent.run("Can I have a coin?", deps=context_with_name)
    print(f"Mood: {result1.output.mood}")
    print(f"Reply: {result1.output.reply}")

    print("\n" + "="*30 + "\n")

    print("--- RUN 2: NO NAME ---")
    result2 = await agent.run("Give me a blueberry!", deps=context_without_name)
    print(f"Mood: {result2.output.mood}")
    print(f"Reply: {result2.output.reply}")

if __name__ == "__main__":
    asyncio.run(main())