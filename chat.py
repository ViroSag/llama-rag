from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# LOAD existing database (FAST)
vectorstore = Chroma(
    persist_directory="./db",
    embedding_function=embeddings
)

llm = OllamaLLM(model="llama3")

while True:
    query = input("Ask something: ")

    retrieved_docs = vectorstore.similarity_search(query)

    context = "\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
Answer based ONLY on this context:

{context}

Question: {query}
"""

    response = llm.invoke(prompt)
    print("\nAnswer:", response)
