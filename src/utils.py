from langchain.docstore.document import Document
from sentence_transformers import SentenceTransformer
from typing import List
from langchain_community.document_loaders import PyPDFDirectoryLoader
import traceback
import re
from datasets import load_dataset

# filter metada and combine title + summary + content
def filter_metadata(docs:List)-> List[Document]:
    filtered_docs = []
    for doc in docs:
        source = doc["source"]
        title=doc["title"]
        filtered_docs.append(Document(page_content=doc["content"],
                                      metadata={"source": source, "title": title}))
    return filtered_docs


def load_and_filter_pdfs(docs):
    try:
        print("Loading AI papers...")
        if docs==[]:
            print("No documents found")
        print("AI papers loaded successfully!")
        return filter_metadata(docs)
    except Exception as e:
        print("An error occurred while loading the data!")
        traceback.print_exc()


def clean_text(text):
  text = text.replace('\n', ' ')
  text = re.sub(r'\s+', ' ', text)
  text = text.strip()
  return text

def initiate_embedding(texts="",model_name="all-MiniLM-L6-v2"):
  try:
    model = SentenceTransformer(model_name)
    print("Initiating embedding...")
    embeddings = model.encode(texts,show_progress_bar = True)
    print("Embedding completed successfully.")
    return embeddings
  except Exception as e:
    print("An error occurred:")
    traceback.print_exc()

