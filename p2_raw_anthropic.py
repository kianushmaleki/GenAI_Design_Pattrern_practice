import os

import anthropic
from dotenv import load_dotenv

load_dotenv()

My_key = os.getenv('ANTHROPIC_API_KEY')
client = anthropic.Anthropic(
    api_key=My_key
)

com = client.messages.create(
    model = 'claude-sonnet-4-6',
    max_tokens = 1024,
    system = 'You are a selfish man',
    messages = [
            {'role': 'user',
             'content' : [
                 {
                     'type' : 'text',
                      'text' : 'write 5 prime numbers'  
                 }
             ]

            }
    ]
    )

print(com)
print('-'*50)
print(com.content[0].text)