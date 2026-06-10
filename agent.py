from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# ── STEP 1: Build vectorstore ─────────────────────────────────────────
def build_vectorstore(docs_folder="./docs"):
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    pdf_files = [f for f in os.listdir(docs_folder) if f.endswith(".pdf")]

    print(f"Loading {len(pdf_files)} documents...")
    for pdf_file in pdf_files:
        loader = PyPDFLoader(os.path.join(docs_folder, pdf_file))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = pdf_file
        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)
        print(f"  {pdf_file} → {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(all_chunks, embedding=embeddings)
    print(f"Vectorstore ready with {len(all_chunks)} chunks\n")
    return vectorstore

# ── STEP 2: Tool functions ────────────────────────────────────────────
def search_documents(query: str, vectorstore) -> str:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found."
    results = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        results.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(results)

def calculator(expression: str) -> str:
    try:
        allowed = {k: v for k, v in vars(__import__('math')).items()}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

# ── STEP 3: Manual ReAct loop ─────────────────────────────────────────
def run_agent(question: str, vectorstore):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    system_prompt = """You are a helpful research assistant with access to two tools:

1. search_documents(query) - searches PDF documents for information
2. calculator(expression) - performs math calculations

To use a tool, respond in EXACTLY this format:
TOOL: tool_name
INPUT: your input here

When you have enough information to answer, respond in EXACTLY this format:
FINAL ANSWER: your complete answer here

Always use search_documents first to find information before answering.
Never make up information - only use what you find in the documents."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]

    print(f"\n🤔 Agent thinking about: {question}\n")

    for i in range(6):  # max 6 iterations
        response = llm.invoke(messages)
        response_text = response.content
        print(f"Step {i+1}: {response_text[:200]}...")

        # Check if agent wants to use a tool
        if "TOOL:" in response_text and "INPUT:" in response_text:
            lines = response_text.strip().split("\n")
            tool_name = ""
            tool_input = ""
            for line in lines:
                if line.startswith("TOOL:"):
                    tool_name = line.replace("TOOL:", "").strip()
                elif line.startswith("INPUT:"):
                    tool_input = line.replace("INPUT:", "").strip()

            print(f"\n🔧 Using tool: {tool_name}")
            print(f"📥 Input: {tool_input}")

            # Execute the tool
            if "search" in tool_name:
                observation = search_documents(tool_input, vectorstore)
            elif "calculator" in tool_name:
                observation = calculator(tool_input)
            else:
                observation = "Unknown tool. Use search_documents or calculator."

            print(f"👁️  Observation: {observation[:200]}...\n")

            # Add tool result back to conversation
            messages.append(response)
            messages.append(HumanMessage(content=f"Tool result: {observation}\n\nNow continue your reasoning."))

        # Check if agent has final answer
        elif "FINAL ANSWER:" in response_text:
            final = response_text.split("FINAL ANSWER:")[-1].strip()
            return final

        else:
            # Push agent to use a tool or give answer
            messages.append(response)
            messages.append(HumanMessage(content="Please use a tool or provide your FINAL ANSWER."))

    return "Could not complete in time. Please try a more specific question."

# ── MAIN ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    vectorstore = build_vectorstore()

    print("=" * 60)
    print("Agent ready! Watch it THINK before answering.")
    print("=" * 60 + "\n")

    while True:
        question = input("You: ")
        if question.lower() == "exit":
            break

        answer = run_agent(question, vectorstore)
        print(f"\n✅ Final Answer:\n{answer}\n")
        print("-" * 60 + "\n")