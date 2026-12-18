
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# 1. Create documents
docs = [
    Document(
        page_content="Python is a programming language.",
        metadata={"topic": "Python"}
    ),
    Document(
        page_content="Machine learning is a subset of artificial intelligence.",
        metadata={"topic": "ML"}
    ),
    Document(
        page_content="Deep learning uses artificial neural networks.",
        metadata={"topic": "DL"}
    ),
    Document(
        page_content="RAG combines information retrieval with LLM generation.",
        metadata={"topic": "RAG"}
    ),
    Document(
        page_content="LangChain helps developers build LLM applications.",
        metadata={"topic": "LangChain"}
    )
]

# 2. Create Gemini Embedding Model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 3. Create Vector Store
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="my_collection",
    persist_directory="./chroma_db"
)

# 4. Create Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# 5. Give query to Retriever
query = "Explain artificial intelligence"

results = retriever.invoke(query)

# 6. Print retrieved documents
for i, doc in enumerate(results):
    print(f"\nDocument {i+1}:")
    print(doc.page_content)
    print("Metadata:", doc.metadata)
