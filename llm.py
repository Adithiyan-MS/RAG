# llm.py

from config import get_llm_client

client = get_llm_client()

def generate_answer(query, context):
    messages = [
        {"role": "system", "content": "Answer ONLY using the given context."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{query}"}
    ]

    response = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct:novita",
        messages=messages
    )

    return response.choices[0].message.content