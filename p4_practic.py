from transformers import pipeline

pipe = pipeline("text-generation", model = "meta-llama/Llama-3.2-3B-Instruct", device_map='auto')

res = pipe('sup?')

print(res)