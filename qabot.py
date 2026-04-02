import ibm_watsonx_ai
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.metanames import EmbedTextParamsMetaNames
from ibm_watsonx_ai import Credentials
from langchain_ibm import WatsonxLLM, WatsonxEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA
from huggingface_hub import HfFolder
from langchain_ibm import WatsonxLLM
import gradio

def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn
warnings.filterwarnings('ignore')

def get_llm():
    model_id = 'ibm/granite-3-2-8b-instruct'
    parameters = {
        'temperature': 0.5,
        'max_tokens': 256,
    }
    project_id = "skills-network"
    watsonx_llm = WatsonxLLM(
        model_id = model_id, 
        url="https://us-south.ml.cloud.ibm.com", 
        project_id = project_id, 
        params = parameters,
        )
    return watsonx_llm

def document_loader(file):
    loader = PyPDFLoader(file.name)
    loaded_document = loader.load()
    return loaded_document

def text_splitter(data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 100,
    )
    chunks = text_splitter.split_documents(data)
    return chunks

def watsonx_embedding():
    model_id = 'ibm/slate-125m-english-rtrvr'
    project_id = 'skills-network'
    url = "https://us-south.ml.ibmcloud.com"
    embed_params = {
        'temperature': 0,
    }
    watsonx_embedding = WatsonxEmbeddings(
        model_id = model_id,
        url = url,
        project_id = project_id,
        params = embed_params,
    )
    return watsonx_embedding

def vector_database (chunks):
    embedding_model = watsonx_embedding()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding = embedding_model,
    )
    return vectordb

def retriever(file):
    splits = document_loader(file)
    chunks = text_splitter(splits)
    vectordb = vector_database(chunks)
    retriever = vectordb.as_retriever()
    return(retriever)

def retriever_qa(file, query):
    llm = get_llm()
    retriever_obj = retriever(file)
    qa = RetrievalQA.from_chain_type(
        llm = llm,
        chain_type = 'stuff',
        retriever = retriever_obj,
        return_source_documents = True,
    )
    response = qa.invoke(query)
    return response ['result']

rag_application = gradio.interface(
    fn = retriever_qa,
    allow_flagging = False,
    inputs = [
        gradio.File(label="Upload PDF File", file_count="single", file_types=['.pdf'], type="filepath"),
        gradio.Textbox(label="Input Query", lines=2, placeholder="Type your question here...")
    ],
    outputs = gradio.Textbox(label="Output Query"),
    title = 'QA LangChain Documemnt Loading Bot',
    description = "Upload a PDF document and ask any question."
)

rag_application.launch(server_name = '0.0.0.0', server_port = 7860)