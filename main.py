# main.py

from embeddings import get_embedding
from retrieval import retrieve
from llm import generate_answer

documents = [
    "My college is located in Chennai.",
    "The best programming language is Python.",
    "France capital is Paris and it is beautiful."
]

# Create embeddings
doc_embeddings = [get_embedding(doc) for doc in documents]


query = "My college is located in which country"

# Retrieve relevant chunks
top_chunks = retrieve(query, documents, doc_embeddings)

context = "\n".join(top_chunks)

# Generate answer
answer = generate_answer(query, context)

print("ANSWER:\n", answer)