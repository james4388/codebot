import asyncio
import os
os.environ["OPENAI_API_KEY"] = "ollama"
from litellm import acompletion

async def main():
    response = await acompletion(
        model="openai/gemma4:31b",
        messages=[{"role": "user", "content": "make a 500 word poem"}],
        base_url="http://localhost:11434/v1",
        stream=True
    )
    async for chunk in response:
        print(chunk.choices[0].delta.content or "", end="")
    print()

asyncio.run(main())
