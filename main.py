import streamlit as st
# from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceInstructEmbeddings, HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from htmlTemplates import css, bot_template, user_template
from langchain.llms import HuggingFaceHub
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from transformers import pipeline
from langchain.llms import HuggingFacePipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
import html
import os
import requests

# Optional: set LOCAL_LLM_MODEL (for example "google/flan-t5-small") to answer
# with a small model on this computer instead of Mistral-7B on the Hugging Face Hub.
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "").strip()


def get_huggingface_token():
    """Read the Hugging Face token when it is needed, not at import time.

    It comes from .streamlit/secrets.toml (key HUGGINGFACEHUB_API_KEY) or from the
    HUGGINGFACEHUB_API_TOKEN environment variable. Returns None when neither is set.
    """
    token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    if token:
        return token
    try:
        return st.secrets["HUGGINGFACEHUB_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None

def get_pdf_text(pdf_docs): # Understood & No modification reqr
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            # a newline keeps the last word of one page from running into the next
            text += (page.extract_text() or "") + "\n"
    return text


def get_text_chunks(text): # Understood & No modification reqr
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def get_vectorstore(text_chunks):
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    model_kwargs = {'device':'cpu'}
    # Create a dictionary with encoding options, specifically setting 'normalize_embeddings' to False
    encode_kwargs = {'normalize_embeddings': False}
    # Initialize an instance of HuggingFaceEmbeddings with the specified parameters
    embeddings = HuggingFaceEmbeddings(
        model_name=model_id,     # Provide the pre-trained model's path
        model_kwargs=model_kwargs, # Pass the model configuration options
        encode_kwargs=encode_kwargs # Pass the encoding options
    )
    # embeddings = OpenAIEmbeddings()
    # embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
    # Pass the directory path where the embedding model is stored on your system
    # embedding_model_name = "../model/instructor-base"

    # Initialize an instance of HuggingFaceInstructEmbeddings
    # instructor_embeddings = HuggingFaceInstructEmbeddings(
    #     model_name=embedding_model_name,
    #     model_kwargs={"device": "cpu"}  # Specify the device to be used for inference (GPU - "cuda" or CPU - "cpu")
    # )
    # embeddings = instructor_embeddings
    # response = requests.post(api_url, headers=headers, json={"inputs": texts, "options":{"wait_for_model":True}})
    # return response.json()
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore


class MissingTokenError(RuntimeError):
    pass


def get_local_llm(model_name):
    """A small text-to-text model run on this computer through transformers."""
    from transformers import pipeline
    pipe = pipeline("text2text-generation", model=model_name, max_length=256)
    return HuggingFacePipeline(pipeline=pipe)


def get_conversation_chain(vectorstore):
    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
    # # Pass the directory path where the model is stored on your system
    # model_name = "../model/flan-t5-large/"

    # # Initialize a tokenizer for the specified model
    # tokenizer = AutoTokenizer.from_pretrained(model_name)

    # # Initialize a model for sequence-to-sequence tasks using the specified pretrained model
    # model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # # Create a pipeline for text-to-text generation using a specified model and tokenizer
    # pipe = pipeline(
    #     "text2text-generation",  # Specify the task as text-to-text generation
    #     model=model,              # Use the previously initialized model
    #     tokenizer=tokenizer,      # Use the previously initialized tokenizer
    #     max_length=512,           # Set the maximum length for generated text to 512 tokens
    #     temperature=0,            # Set the temperature parameter for controlling randomness (0 means deterministic)
    #     top_p=0.95,  
    #     # do_sample = True,              # Set the top_p parameter for controlling the nucleus sampling (higher values make output more focused)
    #     repetition_penalty=1.15   # Set the repetition_penalty to control the likelihood of repeated words or phrases
    # )

    # # Create a Hugging Face pipeline for local  language model (LLM) using the 'pipe' pipeline
    # llm = HuggingFacePipeline(pipeline=pipe)


    
    # conversation_chain = RetrievalQA.from_chain_type(llm=local_llm, chain_type="stuff", retriever=vectorstore.as_retriever(), return_source_documents=True, memory=memory)


    # llm = ChatOpenAI()
    # llm = HuggingFaceHub(repo_id="google/flan-t5-large", model_kwargs={"temperature":0.5, "max_length":512})
    if LOCAL_LLM_MODEL:
        llm = get_local_llm(LOCAL_LLM_MODEL)
    else:
        token = get_huggingface_token()
        if not token:
            raise MissingTokenError(
                "No Hugging Face token found. Add HUGGINGFACEHUB_API_KEY to "
                ".streamlit/secrets.toml, or set LOCAL_LLM_MODEL to use a small local model."
            )
        llm = HuggingFaceHub(repo_id="mistralai/Mistral-7B-v0.1",
                             huggingfacehub_api_token=token,
                             model_kwargs={"temperature":0.5, "max_length":512})

    
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        memory=memory
    )
    # conversation_chain = RetrievalQA.from_chain_type(
    #     llm=llm,
    #     chain_type="stuff",
    #     retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    #     memory=memory
    # )
    return conversation_chain


def render_message(template, text):
    """Put a chat message into its HTML template as plain text.

    Questions and answers (which can quote PDF text) are escaped, so markup in
    them is shown as text instead of being run by the browser.
    """
    return template.replace("{{MSG}}", html.escape(text))


def handle_userinput(user_question):
    if st.session_state.conversation is None:
        st.warning("Upload your PDFs and click 'Process' first.")
        return
    response = st.session_state.conversation({'question': user_question})
    st.session_state.chat_history = response['chat_history']

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:
            st.write(render_message(user_template, message.content), unsafe_allow_html=True)
        else:
            st.write(render_message(bot_template, message.content), unsafe_allow_html=True)


def main():
    # load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs",
                       page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    st.header("Chat with multiple PDFs :books:")
    user_question = st.text_input("Ask a question about your documents:")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'", accept_multiple_files=True)
        if st.button("Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF first.")
                return
            with st.spinner("Processing"):
                st.write("Processing your documents...")
                st.write("It will take a while based on your cpu and number of documents...")
                # get pdf text
                raw_text = get_pdf_text(pdf_docs)

                # get the text chunks
                text_chunks = get_text_chunks(raw_text)

                # create vector store
                # vectorstore = get_vectorstore(text_chunks)
                vectorstore = get_vectorstore(text_chunks)

                # create conversation chain
                try:
                    st.session_state.conversation = get_conversation_chain(vectorstore)
                except MissingTokenError as error:
                    st.error(str(error))
                    return
                st.success("Documents processed successfully!")


if __name__ == '__main__':
    main()