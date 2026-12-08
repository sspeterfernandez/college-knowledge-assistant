
import ollama

response = ollama.chat(
    model="qwen3.5:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain what a college attendance policy is in two sentences."
        }
    ]
)

print(response["message"]["content"])
