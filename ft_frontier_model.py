from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# 1. Upload your training file
file = client.files.create(
  file=open("data.jsonl", "rb"),
  purpose="fine-tune"
)

# 2. Create the fine-tuning job
job = client.fine_tuning.jobs.create(
  training_file=file.id,
  model="gpt-4o-mini-2024-07-18"
)

print(f"Job started! ID: {job.id}")
