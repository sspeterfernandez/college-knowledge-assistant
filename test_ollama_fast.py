
import time
import ollama

print("Testing Qwen with thinking disabled...")

start = time.time()

response = ollama.chat(
    model="qwen3.5:4b",
    messages=[
        {
            "role": "user",
            "content": "What is 75 percent attendance? Answer in one short sentence."
        }
    ],
    think=False,
    options={
        "num_predict": 100,
        "temperature": 0
    }
)

elapsed = time.time() - start

print("\nAnswer:")
print(repr(response["message"]["content"]))

print("\nThinking:")
print(repr(response["message"].get("thinking", "")))

print("\nTime taken:", round(elapsed, 2), "seconds")
print("Finish reason:", response.get("done_reason"))
