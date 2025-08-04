import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores.pinecone import Pinecone as LangchainPinecone

# Load environment variables
load_dotenv()

# Fetch credentials
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_index = os.getenv("PINECONE_INDEX")
openai_api_key = os.getenv("OPENAI_API_KEY")

# Validate
if not pinecone_api_key or not pinecone_index:
    raise ValueError("Missing Pinecone API key or index name.")

# Step 1: Load & split text
loader = TextLoader("commands.txt")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
splitted_docs = splitter.split_documents(docs)

# Step 2: Create OpenAI embeddings
embeddings = OpenAIEmbeddings(api_key=openai_api_key)

# Step 3: Init Pinecone v3
pc = Pinecone(api_key=pinecone_api_key)
if pinecone_index not in pc.list_indexes().names():
    raise ValueError(f"Index '{pinecone_index}' not found. Create it in Pinecone Console.")

# Step 4: Upload embeddings via Langchain (no api_key here)
vectorstore = LangchainPinecone.from_documents(
    documents=splitted_docs,
    embedding=embeddings,
    index_name=pinecone_index,
)

print("✅ Embedding and upload complete.")

