import os
import asyncio

from transformers import pipeline

# Load the model once
pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-3B-Instruct", device_map="auto")

# Prompt structured for a 1-word answer
prompt = "Instruction: Answer in one word: Positive or Negative.\nText: I am very happy.\nAnswer:"

# Generate only 1 token (The "Poor Man's" Logit Mask)
result = pipe(prompt, max_new_tokens=1, clean_up_tokenization_spaces=True)
print(result)
print('-'*50)
print(result[0]['generated_text'])
print('-'*50)
print(result[0]['generated_text'].split('Answer:')[-1].strip())
print('-'*50)
