from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI
import os, sys
from pathlib import Path
import tiktoken
import logging
from dotenv import load_dotenv
load_dotenv(verbose=True)
# ===== Logging =====
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
logger.addHandler(console_handler)

client = AzureOpenAI(
    api_key=os.environ["OPENAI_KEY"],
    azure_endpoint=os.environ["OPENAI_ENDPOINT"],
    api_version="2024-02-01"
)
search = SearchClient(
    os.environ["SEARCH_ENDPOINT"],
    os.environ["SEARCH_INDEX"],
    AzureKeyCredential(os.environ["SEARCH_KEY"])
)

# Index Schema：
#id	Edm.String	key
#content	Edm.String
#vector	Collection(Edm.Single)	Vector（Dim=1536）
#
def clear_existing_vectors(batch_size: int = 1000):
    """Delete existing documents from the search index so old vectors do not persist."""
    results = search.search(search_text="*", select=["id"], top=batch_size)
    batch = []
    deleted = 0

    for doc in results:
        doc_id = doc.get("id")
        if not doc_id:
            continue
        batch.append({"id": doc_id})
        if len(batch) >= batch_size:
            search.delete_documents(documents=batch)
            deleted += len(batch)
            batch = []

    if batch:
        search.delete_documents(documents=batch)
        deleted += len(batch)

    if deleted == 0:
        print("No existing guidelines found in the index.")
    else:
        print(f"Deleted {deleted} existing guideline chunks from the index.")


def import_guideline_to_vectordb(filepath):
    txt = ""
    # ===== STEP 1: Load guideline data =====
    with open(filepath, "r", encoding="utf-8") as f:
        txt = f.read()

    # ===== STEP 2: Chunk =====
    def chunk(text, size=400):
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        for i in range(0, len(tokens), size):
            yield enc.decode(tokens[i:i+size])

    chunks = list(chunk(txt))

    # ===== STEP 3: Upload to Cognitive Search =====
    for i, c in enumerate(chunks):
        vec = client.embeddings.create(model=os.environ["EMBED_MODEL"], input=c).data[0].embedding
        search.upload_documents([{"id": str(i), "content": c, "vector": vec}])

    print("Import Successful!")


def main()-> int:
    if len(sys.argv) < 2:
        print("Usage: python this.py <guideline file>")
        return 1

    guidelinetxt = Path(sys.argv[1])
    if not guidelinetxt.exists():
        logger.error(f"file not found: {guidelinetxt}")
        return 1
        
    logger.info("Deleting exists data")
    clear_existing_vectors()
    logger.info("Start to import data")
    import_guideline_to_vectordb(guidelinetxt)
    return 0

if __name__ == "__main__":
    logger.info("main entry...")
    sys.exit(main())
