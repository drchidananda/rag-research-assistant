from typing import List
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.config import settings

class Citation(BaseModel):
    source_index: int = Field(description="The 1-based index of the source document used in the inline citation (e.g., 1 for [1])")
    source_file: str = Field(description="The filename of the source document")
    title: str = Field(description="The title of the research paper")
    page: int = Field(description="The 1-based page number of the source document where the fact was found")
    snippet: str = Field(description="The exact snippet of text cited from the source document")

class GroundedAnswer(BaseModel):
    answer: str = Field(description="The detailed answer to the query, containing inline citations like [1], [2], etc. to back up facts.")
    citations: List[Citation] = Field(description="The list of all citations referenced in the answer.")

def get_vectorstore():
    """
    Initializes and returns the Chroma vector DB.
    """
    from src.embeddings import get_embeddings
    embeddings = get_embeddings()
    
    return Chroma(
        persist_directory=str(settings.DB_DIR),
        embedding_function=embeddings,
        collection_name="research_papers"
    )

def retrieve_and_generate(query: str, k: int = 5) -> GroundedAnswer:
    """
    Retrieves relevant paper chunks and generates a citation-backed grounded answer.
    """
    db = get_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": k})
    retrieved_docs = retriever.invoke(query)
    
    if not retrieved_docs:
        return GroundedAnswer(
            answer="No relevant documents were found in the database. Please ingest some research papers first.",
            citations=[]
        )
        
    # If in mock mode, generate response offline using retrieved docs
    if settings.is_mock:
        citations = []
        answer_parts = []
        for idx, doc in enumerate(retrieved_docs[:3], start=1):
            title = doc.metadata.get("title", "Unknown Paper")
            filename = doc.metadata.get("source", "paper.pdf")
            page = doc.metadata.get("page", 0) + 1
            
            citations.append(Citation(
                source_index=idx,
                source_file=filename,
                title=title,
                page=page,
                snippet=doc.page_content[:120].strip()
            ))
            # Extract first sentence as content
            sentences = doc.page_content.split('.')
            first_sentence = sentences[0].strip() if sentences else doc.page_content[:100]
            answer_parts.append(f"Regarding the research on '{query}', {title} [Source {idx}] states that: '{first_sentence}'.")
            
        answer = " ".join(answer_parts)
        if citations:
            citation_marks = "".join(f"[{c.source_index}]" for c in citations)
            answer += f" Therefore, retrieval-augmented models show that this is cited by {citation_marks}."
        else:
            answer = "No source information could be extracted."
            
        return GroundedAnswer(answer=answer, citations=citations)

    # Format the context for the LLM
    context_blocks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        page_num = doc.metadata.get("page", 0) + 1
        block = (
            f"Source [{idx}]:\n"
            f"Title: {doc.metadata.get('title', 'Unknown')}\n"
            f"File: {doc.metadata.get('source', 'Unknown')}\n"
            f"Page: {page_num}\n"
            f"Content: {doc.page_content}\n"
        )
        context_blocks.append(block)
        
    context_str = "\n".join(context_blocks)
    
    # Prompt instructing the LLM
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a scientific research assistant. Answer the user's question based strictly on the provided research paper sources.\n"
         "Every statement you make must be backed by a source document from the context.\n"
         "Use inline citations like [1], [2] to reference the sources. Ensure the indices match the Source [x] numbers given in the context.\n"
         "Do not extrapolate or assume facts not explicitly stated in the context. If the context does not contain enough information to answer, state that you cannot answer based on the retrieved documents."
         "\n\nContext:\n{context}"),
        ("human", "{question}")
    ])
    
    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=0.0,
        openai_api_key=settings.OPENAI_API_KEY
    )
    
    structured_llm = llm.with_structured_output(GroundedAnswer)
    chain = prompt | structured_llm
    
    try:
        response = chain.invoke({
            "context": context_str,
            "question": query
        })
        return response
    except Exception as e:
        print(f"Error calling LLM: {e}")
        # Fallback in case of structured output extraction failure
        return GroundedAnswer(
            answer=f"Error generating answer: {str(e)}",
            citations=[]
        )

if __name__ == "__main__":
    # Test query
    import sys
    test_query = "What are the limitations of large language models?" if len(sys.argv) < 2 else sys.argv[1]
    try:
        res = retrieve_and_generate(test_query)
        print("ANSWER:\n", res.answer)
        print("\nCITATIONS:")
        for cit in res.citations:
            print(f"- [{cit.source_index}] {cit.title} (Page {cit.page}): '{cit.snippet}'")
    except Exception as e:
        print("Error:", e)
