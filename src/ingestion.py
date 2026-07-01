import os
import glob
from pathlib import Path
import arxiv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from src.config import settings

def download_arxiv_papers(query: str = "large language models RAG", limit: int = 25):
    """
    Downloads research papers in PDF format from arXiv.
    """
    import ssl
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
    except AttributeError:
        pass

    print(f"Searching arXiv for '{query}' (limit: {limit})...")
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=limit,
        sort_by=arxiv.SortCriterion.Relevance
    )
    
    os.makedirs(settings.PAPERS_DIR, exist_ok=True)
    
    downloaded = 0
    for r in client.results(search):
        # Clean title to make a safe filename
        safe_title = "".join([c if c.isalnum() or c in " _-" else "_" for c in r.title])
        # Truncate title if it's too long
        safe_title = safe_title[:100].strip()
        filename = f"{safe_title}.pdf"
        filepath = settings.PAPERS_DIR / filename
        
        if not filepath.exists():
            print(f"Downloading [{downloaded+1}/{limit}]: {r.title}...")
            try:
                import urllib.request
                urllib.request.urlretrieve(r.pdf_url, filename=str(filepath))
                downloaded += 1
            except Exception as e:
                print(f"Error downloading {r.title}: {e}")
        else:
            print(f"Already exists: {filename}")
            downloaded += 1
            
        if downloaded >= limit:
            break
            
    print(f"Download complete. Total papers in folder: {len(list(settings.PAPERS_DIR.glob('*.pdf')))}")

def ingest_papers():
    """
    Loads downloaded PDFs, splits them into chunks, embeds them, and stores in Chroma DB.
    """
        
    pdf_files = list(settings.PAPERS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found to ingest. Downloading some sample papers first...")
        download_arxiv_papers()
        pdf_files = list(settings.PAPERS_DIR.glob("*.pdf"))
        if not pdf_files:
            print("Failed to find or download any papers.")
            return

    print(f"Found {len(pdf_files)} PDF papers for ingestion.")
    
    documents = []
    for pdf_path in pdf_files:
        print(f"Parsing {pdf_path.name}...")
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()
            # Enhance metadata with file specific info
            for page in pages:
                page.metadata["title"] = pdf_path.stem.replace("_", " ")
                page.metadata["source"] = pdf_path.name
                page.metadata["file_path"] = str(pdf_path)
            documents.extend(pages)
        except Exception as e:
            print(f"Error parsing {pdf_path.name}: {e}")
            
    if not documents:
        print("No document pages parsed successfully.")
        return

    print(f"Split pages into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from {len(pdf_files)} documents.")
    
    print("Initializing embedding model and vector database...")
    from src.embeddings import get_embeddings
    embeddings = get_embeddings()
    
    # Initialize Chroma and persist chunks
    vectorstore = Chroma(
        persist_directory=str(settings.DB_DIR),
        embedding_function=embeddings,
        collection_name="research_papers"
    )
    
    print("Indexing chunks into Chroma database (this may take a minute)...")
    # Batch adding to avoid Chroma API limits or timeout
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectorstore.add_documents(batch)
        print(f"Indexed chunks {i} to {min(i + batch_size, len(chunks))}")
        
    print("Ingestion pipeline finished successfully!")

if __name__ == "__main__":
    # If run directly, run the ingestion process
    try:
        ingest_papers()
    except Exception as e:
        print(f"Ingestion failed: {e}")
