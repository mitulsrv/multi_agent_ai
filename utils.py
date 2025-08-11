import asyncio
import functools
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL_CHAT

async def call_openai_chat(messages, model=OPENAI_MODEL_CHAT, max_tokens=800):
    """Shared OpenAI chat function to avoid duplication"""
    if not OPENAI_API_KEY:
        raise ValueError("OpenAI API key not configured")
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    fn = functools.partial(
        client.chat.completions.create,
        model="gpt-4o-mini", 
        messages=messages, 
        max_tokens=max_tokens, 
        temperature=0.0
    )
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(None, fn)
    return resp.choices[0].message.content
