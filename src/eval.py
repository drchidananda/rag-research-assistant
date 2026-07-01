import time
from src.retrieval import retrieve_and_generate

# List of evaluation questions relevant to the typical LLM / RAG search corpus
EVAL_QUESTIONS = [
    "What is Retrieval-Augmented Generation (RAG)?",
    "What are the main limitations of large language models?",
    "How does chunk size affect retrieval in RAG?",
    "What embedding models are commonly used for scientific texts?",
    "How do agents use tools in large language model workflows?",
    "Explain the concept of fine-tuning versus retrieval.",
    "What is the role of vector databases in semantic search?"
]

def run_evaluation():
    print("=" * 60)
    print("Starting Evaluation of RAG Pipeline")
    print("=" * 60)
    
    total_questions = len(EVAL_QUESTIONS)
    citations_returned_count = 0
    valid_citations_count = 0
    total_citations_evaluated = 0
    total_time = 0.0
    
    results = []
    
    for i, question in enumerate(EVAL_QUESTIONS, start=1):
        print(f"\n[{i}/{total_questions}] Question: {question}")
        start_time = time.time()
        
        try:
            res = retrieve_and_generate(question)
            elapsed = time.time() - start_time
            total_time += elapsed
            
            citations = res.citations
            answer = res.answer
            
            has_citations = len(citations) > 0
            if has_citations:
                citations_returned_count += 1
                
            print(f"--> Response length: {len(answer)} chars (Time: {elapsed:.2f}s)")
            print(f"--> Citations found: {len(citations)}")
            
            # Basic validation of citations
            invalid_cits = 0
            for cit in citations:
                total_citations_evaluated += 1
                # A citation is considered valid if it has a file name, title, page, and a non-empty snippet
                is_valid = (
                    bool(cit.source_file) and 
                    bool(cit.title) and 
                    cit.page > 0 and 
                    bool(cit.snippet)
                )
                if is_valid:
                    valid_citations_count += 1
                else:
                    invalid_cits += 1
                    
            results.append({
                "question": question,
                "has_citations": has_citations,
                "num_citations": len(citations),
                "invalid_citations": invalid_cits,
                "elapsed": elapsed,
                "answer_snippet": answer[:150] + "..." if len(answer) > 150 else answer
            })
            
        except Exception as e:
            print(f"--> Failed to evaluate question: {e}")
            results.append({
                "question": question,
                "error": str(e),
                "elapsed": 0.0
            })
            
    # Print Summary Report
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY REPORT")
    print("=" * 60)
    
    successful_runs = [r for r in results if "error" not in r]
    num_success = len(successful_runs)
    
    if num_success > 0:
        avg_time = total_time / num_success
        citation_rate = (citations_returned_count / num_success) * 100
        citation_validity = (valid_citations_count / total_citations_evaluated * 100) if total_citations_evaluated > 0 else 0.0
        
        print(f"Total Questions Evaluated : {total_questions}")
        print(f"Successfully Answered      : {num_success}/{total_questions}")
        print(f"Average Response Time     : {avg_time:.2f}s")
        print(f"Citation Rate (% Queries)  : {citation_rate:.1f}%")
        print(f"Citation Validity Rate     : {citation_validity:.1f}% ({valid_citations_count}/{total_citations_evaluated} citations valid)")
    else:
        print("All evaluation queries failed. Is Chroma DB empty or OPENAI_API_KEY missing?")
        
    print("\nDetailed Query Table:")
    for idx, r in enumerate(results, start=1):
        if "error" in r:
            print(f"{idx}. [FAIL] Q: '{r['question']}' | Error: {r['error']}")
        else:
            status = "PASS" if r['has_citations'] and r['invalid_citations'] == 0 else "PARTIAL"
            print(f"{idx}. [{status}] Q: '{r['question']}' | Citations: {r['num_citations']} | Time: {r['elapsed']:.2f}s")
            
    print("=" * 60)

if __name__ == "__main__":
    run_evaluation()
