from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from duckduckgo_search import DDGS

load_dotenv()

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load ChromaDB
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = db.as_retriever(search_kwargs={"k": 2})

# RAG Tool
@tool

def search_pdf(query: str) -> str:
    """
    Search the PDF and return relevant information.
    Always use this tool for questions about cancer.
    """

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    print("\nRETRIEVED CONTEXT:\n")
    print(context)

    return context

@tool
def calculator(expression: str) -> str:
    """
    Use this tool for mathematical calculations.
    """
    return str(eval(expression))

@tool
def web_search(query: str) -> str:
    """
    Search the internet for current information.
    """

    results = DDGS().text(query, max_results=3)

    output = []

    for result in results:
        output.append(
            f"{result['title']} - {result['href']}"
        )
    return "\n".join(output)

# LLM
llm = ChatGroq(
    model_name="meta-llama/llama-4-scout-17b-16e-instruct"
)

print(search_pdf.name)


# Agent
agent = create_react_agent(
    llm,
    tools=[search_pdf,calculator,web_search],
    prompt= """
You are a multi-tool assistant.

For questions about cancer or information in the PDF,
use search_pdf.

For mathematical calculations,
use calculator.

For current events, internet information, companies,
people, or facts not present in the PDF,
use web_search.

Always use the appropriate tool before answering.

Do not make up information.

If search_pdf returns information, summarize it clearly.

If information is not found in the PDF, use web_search if appropriate.
"""
)

# Question
question = input("Ask a question: ")

response = agent.invoke(
    {
        "messages": [
            (
                "user",
                question
            )
        ]
    }
)

print("\nANSWER:\n")
print(response["messages"][-1].content)