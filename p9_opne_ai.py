
from openai import OpenAI
from dotenv import load_dotenv

# Load variables from .env into the system environment
load_dotenv()

# The client automatically finds os.environ.get("OPENAI_API_KEY")
client = OpenAI()

def ask_gpt(prompt):
    try:
        response = client.chat.completions.create(
            model="gpt-4o",what 
            messages=[
                {"role": "system", "content": "You are a witty coding assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        # This will catch things like 'insufficient quota' or 'invalid API key'
        return f"An error occurred: {e}"

# Test it out
print(ask_gpt("Explain the concept of 'recursion' using a pizza analogy."))