import bs4
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = InMemoryVectorStore(embeddings)


def get_docs():
    """
        Get documents from a specific url
        :return: a list of doc
    """
    # Only keep post title, headers, and content from the full HTML.
    bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs={"parse_only": bs4_strainer},
    )
    docs = loader.load()
    assert len(docs) == 1
    print(f"Total characters: {len(docs[0].page_content)}")
    return docs


def get_chunks(docs):
    """
    split the docs to small chunks
    :return: a list of small chunks
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # chunk size (characters)
        chunk_overlap=200,  # chunk overlap (characters)
        add_start_index=True,  # track index in original document
    )
    all_chunks = text_splitter.split_documents(docs)
    print(f"Split blog post into {len(all_chunks)} sub-documents.")
    return all_chunks


def save(chunks: List[Document]):
    """
    Save all chunks to vector store
    :param chunks: a list of chunks
    :return: null
    """
    document_ids = vector_store.add_documents(documents=chunks)
    print(document_ids[:3])


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retriever = vector_store.as_retriever(k=2)
    retrieved_docs = retriever.invoke(query)
    serialized = "\n\n".join(f"Source: {doc.metadata}\nContent: {doc.page_content}" for doc in retrieved_docs)
    return serialized, retrieved_docs


def main():
    docs = get_docs()
    chunks = get_chunks(docs)
    save(chunks)
    tools = [retrieve_context]
    # If desired, specify custom instructions
    prompt = (
        "You have access to a tool that retrieves context from a blog post. "
        "Use the tool to help answer user queries."
    )
    model = init_chat_model("gpt-4.1")
    agent = create_agent(model, tools, system_prompt=prompt)

    query = (
        "What is the standard method for Task Decomposition?\n\n"
        "Once you get the answer, look up common extensions of that method."
    )

    # for event in agent.stream({"messages": [{"role": "user", "content": query}]}, stream_mode="values", ):
    #     event["messages"][-1].pretty_print()

    result = agent.invoke({"messages": HumanMessage(content=query)})
    print(result["messages"][-1].content)


if __name__ == '__main__':
    main()
