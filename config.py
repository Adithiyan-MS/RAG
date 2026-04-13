# config.py

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 🔥 loads .env file

def get_llm_client():
    return OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=os.environ.get("HF_TOKEN")
    )