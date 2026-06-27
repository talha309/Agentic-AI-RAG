import os
import time
from typing import Annotated, Sequence
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

# from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Load env
load_dotenv()

DB_FOLDER_PATH = "faiss_index"

API_KEY = os.getenv("GROK_API_KEY")  # ✅ better

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3
)

# Embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# --- VECTOR DB ---
if os.path.exists(DB_FOLDER_PATH):
    print("🚀 Loading existing FAISS index...")
    vector_store = FAISS.load_local(
        DB_FOLDER_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:
    print("❌ Creating new FAISS index...")

    loader = PyPDFLoader(
        r"C:\portfolio-project\Agentic-AI-RAG\Junior_AI_Developer_Knowledge_Base_Full.pdf"
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    total_chunks = len(chunks)

    if total_chunks >= 100:
        batch_size = 50
        vector_store = None

        print(f"Processing {total_chunks} chunks...")

        for i in range(0, total_chunks, batch_size):
            batch = chunks[i:i + batch_size]

            print(f"Batch {i} → {i + len(batch)}")

            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)

            if i + batch_size < total_chunks:
                print("⏳ Waiting for API cooldown...")
                time.sleep(60)

    else:
        vector_store = FAISS.from_documents(chunks, embeddings)

    print("💾 Saving FAISS index...")
    vector_store.save_local(DB_FOLDER_PATH)

# Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# --- TOOL ---
@tool
def rag_tool(query: str) -> dict:
    """Retrieve context from PDF"""
    print("The Result is",result)
    result = retriever.invoke(query)

    content = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    if not content:
        return {
            "query": query,
            "context": ["No relevant info found"],
            "metadata": []
        }

    return {
        "query": query,
        "context": content,
        "metadata": metadata
    }

tools = [rag_tool]
llm_with_tools = llm.bind_tools(tools)

# --- GRAPH STATE ---
class State(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# --- CHAT NODE ---
def chat_node(state: State):
    messages = state.get("messages", [])

    system_prompt = SystemMessage(
        content=(
            "You are an Company Assistent. "
            "Return clean markdown answers."
        )
    )

    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [system_prompt] + messages

    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}

# Tool node
tool_node = ToolNode(tools)

# Graph
graph = StateGraph(State)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile()

# --- RUN ---
query = input("Ask here: ")

result = chatbot.invoke({
    "messages": [HumanMessage(content=query)]
})

print("\n--- OUTPUT ---\n")
print(result["messages"][-1].content)