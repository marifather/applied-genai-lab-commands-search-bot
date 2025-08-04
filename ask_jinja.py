import os
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader
from langchain_community.vectorstores.pinecone import Pinecone as LangchainPinecone
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import HumanMessage
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

pinecone_index = os.getenv("PINECONE_INDEX")
openai_api_key = os.getenv("OPENAI_API_KEY")

# Embedding model & LLM
embeddings = OpenAIEmbeddings(api_key=openai_api_key)
llm = ChatOpenAI(api_key=openai_api_key, model="gpt-3.5-turbo")

# Vectorstore retriever
retriever = LangchainPinecone.from_existing_index(
    index_name=pinecone_index,
    embedding=embeddings,
).as_retriever()

# Jinja template setup
env = Environment(loader=FileSystemLoader("templates"))
jinja_template = env.get_template("rag_prompt.jinja")

# CLI loop
while True:
    query = input("\n🔍 Ask your question (or type 'exit'): ")
    if query.lower() in ["exit", "quit"]:
        break

    # Step 1: Retrieve documents
    docs = retriever.get_relevant_documents(query)
    doc_texts = [doc.page_content for doc in docs]

    # Step 2: Render prompt using Jinja
    prompt_text = jinja_template.render(context=doc_texts, question=query)

    # Step 3: Send to LLM manually
    response = llm([HumanMessage(content=prompt_text)])

    # Step 4: Print response
    print("\n🧠 Answer:", response.content)

