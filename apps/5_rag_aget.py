from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

### session state
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def process_document(path):

    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()
    len(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    len(chunks)

    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",output_dimensionality=1536)
    vector_store = InMemoryVectorStore.from_documents(documents=chunks,embedding=embedding )

    @tool
    def retriever_tool(query:str):
        """ This tool can help you to retrieve the relevant data of the PDF Documents, and these pdf
            documents have details about medical reports. """
        print("Tool Called: ", query)
        docs = vector_store.similarity_search(query=query, k=4)
        context = ""
        for doc in docs:
            context += doc.page_content + "\n\n"
        return context

    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

    System_Prompt = """
    You are a helpful assistant that answers questions using retrieved context.
    ALWAYS use the `retriever_tool` for questions requiring external knowledge.
    If the user asks multiple questions, break them down and call `retriever_tool`
    separately for EACH question, with a focused query for each.
    """

    agent = create_agent(
        model=llm,
        tools=[retriever_tool],
        system_prompt=System_Prompt,
        checkpointer=InMemorySaver()
    )

    st.session_state.agent = agent
    st.session_state.document_uploaded = True

if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="Select PDF Files", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing..."):
            path = "./doc_files/"
            for file in uploaded:
                with open(path + file.name, "wb") as f:
                    f.write(file.getvalue())

            process_document(path)
            st.rerun()


st.subheader("📜 TaskBot - Manage Your Tasks")



if st.session_state.document_uploaded and st.session_state.agent:
    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)


    query = st.chat_input("Ask anything related to uploaded documents....")
    if query:
        st.session_state.messages.append({"role":"user", "content":query})

        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages":[{"role":"user", "content":query}]},
            {"configurable":{"thread_id":1}}
        )

        answer = response["messages"][-1].content
        st.chat_message("ai").markdown(answer[0]["text"])
        st.session_state.messages.append({"role":"ai", "content":answer[0]["text"]})