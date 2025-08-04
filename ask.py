import os
from dotenv import load_dotenv
from langchain_community.vectorstores.pinecone import Pinecone as LangchainPinecone
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

pinecone_index = os.getenv("PINECONE_INDEX")
openai_api_key = os.getenv("OPENAI_API_KEY")

# Step 1: Embedding model & LLM
embeddings = OpenAIEmbeddings(api_key=openai_api_key)
llm = ChatOpenAI(api_key=openai_api_key, model="gpt-3.5-turbo")

# Step 2: Vectorstore retriever
retriever = LangchainPinecone.from_existing_index(
    index_name=pinecone_index,
    embedding=embeddings,
).as_retriever()

# Step 3: Prompt (optional – LangChain uses default if not set)
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Use the following information to answer the question.

Context:
{context}

Question:
{question}
""")

# Step 4: Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",  # or "refine" / "map_reduce"
    return_source_documents=True
)

# Step 5: Ask
while True:
    query = input("\n🔍 Ask your question (or type 'exit'): ")
    if query.lower() in ["exit", "quit"]:
        break

    response = qa_chain.invoke({"query": query})
    print("\n🧠 Answer:", response["result"])

