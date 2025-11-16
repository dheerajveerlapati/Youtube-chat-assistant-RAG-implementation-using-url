!pip install -q youtube-transcript-api langchain faiss-cpu tiktoken python-dotenv openai

import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found.")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

def fetch_transcript(video_id, languages=("en",)):
    try:
        tlist = YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
        return " ".join(x["text"] for x in tlist), tlist
    except:
        return None, None

video_id = "Gfr50f6ZBvo"
transcript, transcript_list = fetch_transcript(video_id)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
index_path = "faiss_index"

if os.path.exists(index_path):
    vector_store = FAISS.load_local(index_path, embeddings)
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

def get_retrieved_context(q):
    return retriever.get_relevant_documents(q)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Answer ONLY from the transcript context.\n"
        "If insufficient, say you don't know.\n\n"
        "{context}\n\nQuestion: {question}\n\nAnswer:"
    ),
)

def answer_from_transcript(question):
    docs = get_retrieved_context(question)
    if not docs:
        return "No relevant context."
    ctx = "\n\n".join(d.page_content for d in docs)
    p = prompt.format(context=ctx, question=question)
    r = llm(p)
    return r.content if hasattr(r, "content") else str(r)

question = "Is nuclear fusion discussed in this video? If yes, what was discussed?"
print(answer_from_transcript(question))
