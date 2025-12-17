from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from werkzeug.utils import secure_filename
from src.vector_store import get_vector_store
from src.llm.factory import get_llm_backend
from src.ingestion import ingest_file
from src.citations import format_sources_for_response, annotate_pdf, create_citation_summary
import os
import json

app = Flask(__name__)

# Ensure the data directory exists
data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

@app.route("/", methods=["GET"])
def index():
    """Render the index.html page."""
    return render_template("index.html")

@app.route("/api/check-document", methods=["POST"])
def check_document():
    """Check if a document already exists in memory."""
    try:
        data = request.get_json()
        if not data or "filename" not in data:
            return jsonify({"error": "Missing filename"}), 400
        
        filename = secure_filename(data["filename"])
        vector_store = get_vector_store()
        
        if vector_store.collection_exists(filename):
            collection_info = vector_store.get_collection_info(filename)
            return jsonify({
                "exists": True,
                "collection_info": collection_info,
                "filename": filename
            }), 200
        else:
            return jsonify({"exists": False}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/upload", methods=["POST"])
def upload_file():
    """Handle PDF file uploads and trigger ingestion."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part in the request"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Save the file
        filename = secure_filename(file.filename)
        file_path = os.path.join(data_dir, filename)
        file.save(file_path)

        # Trigger ingestion (creates/switches to unique collection)
        vector_store = get_vector_store()
        if ingest_file(file_path):
            # Set this document as active for queries
            vector_store.set_active_document(filename)
            return jsonify({
                "status": "ingested",
                "message": f"File '{filename}' ingested and set as active"
            }), 200
        else:
            return jsonify({"error": "File ingestion failed"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/use-existing", methods=["POST"])
def use_existing():
    """Use an existing document from memory without re-ingesting."""
    try:
        data = request.get_json()
        if not data or "filename" not in data:
            return jsonify({"error": "Missing filename"}), 400
        
        filename = data["filename"]
        vector_store = get_vector_store()
        
        # Simply switch to the existing collection
        vector_store.set_active_document(filename)
        collection_info = vector_store.get_collection_info(filename)
        
        return jsonify({
            "message": f"Now using existing document '{filename}'",
            "collection_info": collection_info
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/update-document", methods=["POST"])
def update_document():
    """Re-ingest a document to update its collection."""
    try:
        data = request.get_json()
        if not data or "filename" not in data:
            return jsonify({"error": "Missing filename"}), 400
        
        filename = data["filename"]
        file_path = os.path.join(data_dir, filename)
        
        if not os.path.exists(file_path):
            return jsonify({"error": "File not found on disk"}), 404
        
        # Re-ingest the file (will overwrite the collection)
        vector_store = get_vector_store()
        if ingest_file(file_path):
            vector_store.set_active_document(filename)
            return jsonify({
                "message": f"Document '{filename}' updated successfully"
            }), 200
        else:
            return jsonify({"error": "File ingestion failed"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/pdf/<filename>", methods=["GET"])
def serve_pdf(filename):
    """Serve PDF files for viewing."""
    try:
        from flask import send_from_directory
        return send_from_directory(data_dir, filename)
    except Exception as e:
        return jsonify({"error": str(e)}), 404

@app.route("/api/annotate-pdf", methods=["POST"])
def annotate_pdf_endpoint():
    """Generate an annotated PDF with highlighted sources."""
    try:
        data = request.get_json()
        if not data or "filename" not in data or "query" not in data:
            return jsonify({"error": "Missing filename or query"}), 400
        
        filename = data["filename"]
        query = data["query"]
        source_index = data.get("source_index")  # Optional: annotate specific source only
        
        # Get file path
        file_path = os.path.join(data_dir, filename)
        if not os.path.exists(file_path):
            return jsonify({"error": "PDF file not found"}), 404
        
        # Get relevant sources
        vector_store = get_vector_store()
        results_with_scores = vector_store.search_with_scores(query, k=5)
        
        # Format sources
        all_sources = format_sources_for_response(results_with_scores, max_sources=5)
        
        if not all_sources:
            return jsonify({"error": "No relevant sources found"}), 404
        
        # If source_index is specified, annotate only that source
        if source_index is not None and 0 <= source_index < len(all_sources):
            sources_to_annotate = [all_sources[source_index]]
            output_suffix = f"_source{source_index + 1}"
        else:
            sources_to_annotate = all_sources
            output_suffix = ""
        
        # Annotate PDF
        annotated_path = annotate_pdf(
            file_path, 
            sources_to_annotate,
            output_dir="data/annotated"
        )
        
        # Rename with custom suffix if needed
        if output_suffix:
            base_name = os.path.basename(annotated_path)
            dir_name = os.path.dirname(annotated_path)
            name_parts = base_name.rsplit('.', 1)
            new_name = f"{name_parts[0]}{output_suffix}.{name_parts[1]}"
            new_path = os.path.join(dir_name, new_name)
            os.rename(annotated_path, new_path)
            annotated_path = new_path
        
        annotated_filename = os.path.basename(annotated_path)
        
        return jsonify({
            "message": "PDF annotated successfully",
            "annotated_filename": annotated_filename,
            "sources_count": len(sources_to_annotate)
        }), 200
        
    except Exception as e:
        print(f"Error in annotate_pdf_endpoint: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/annotated/<filename>", methods=["GET"])
def serve_annotated_pdf(filename):
    """Serve annotated PDF files."""
    try:
        from flask import send_from_directory
        annotated_dir = "data/annotated"
        return send_from_directory(annotated_dir, filename)
    except Exception as e:
        return jsonify({"error": str(e)}), 404

@app.route("/api/clear-db", methods=["POST"])
def clear_database():
    """Clear all documents from the vector database."""
    try:
        vector_store = get_vector_store()
        vector_store.clear()
        return jsonify({"message": "Database cleared successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/chat", methods=["POST"])
def chat():
    """Handle chat queries and return streaming LLM responses with citations via Server-Sent Events."""
    try:
        data = request.get_json()
        if not data or "message" not in data:
            return jsonify({"error": "Invalid request payload"}), 400

        user_query = data["message"]
        include_citations = data.get("include_citations", True)

        # Retrieve relevant documents with scores (increased k for better context)
        vector_store = get_vector_store()
        results_with_scores = vector_store.search_with_scores(user_query, k=15)  # More results for comprehensive coverage
        
        # Get LLM info for stats
        llm = get_llm_backend()
        
        # Get model name from different LLM providers
        model_name = 'Unknown'
        if hasattr(llm, 'model_name') and llm.model_name:
            model_name = llm.model_name
        elif hasattr(llm, 'model') and llm.model:
            model_name = llm.model
        
        # Format provider name for display
        provider_class = llm.__class__.__name__
        provider_display = provider_class.replace('LLM', '').replace('_', ' ').strip()
        if provider_display.lower() == 'groq':
            provider_display = 'Groq'
        elif provider_display.lower() == 'openai' or provider_display.lower() == 'openaigpt':
            provider_display = 'OpenAI'
        elif provider_display.lower() == 'local':
            provider_display = 'Local (llama.cpp)'
        
        llm_info = {
            "provider": provider_display,
            "model": model_name
        }
        
        # DEBUG: Print LLM info
        print(f"🤖 LLM Info: Provider={provider_display}")
        
        # DEBUG: Print all scores
        print(f"\n🔍 DEBUG: Retrieved {len(results_with_scores)} results")
        for i, (doc, score) in enumerate(results_with_scores[:5], 1):
            print(f"  [{i}] Score: {score:.4f} - {doc.page_content[:80]}...")
        print()
        
        # Format sources for response
        sources = format_sources_for_response(results_with_scores, max_sources=5)
        
        # Extract context from top results
        context_parts = []
        seen_content = set()  # To avoid duplicates
        seen_pages = {}  # Track chunks per page for diversity
        
        for doc, score in results_with_scores:
            # Skip exact duplicate content
            content_hash = hash(doc.page_content)
            if content_hash in seen_content:
                continue
            
            # Limit chunks from same page to improve diversity
            page_key = f"{doc.metadata.get('source', 'Unknown')}_{doc.metadata.get('page', 'N/A')}"
            if page_key in seen_pages and seen_pages[page_key] >= 2:  # Max 2 chunks per page
                continue
            
            seen_content.add(content_hash)
            seen_pages[page_key] = seen_pages.get(page_key, 0) + 1
            
            # Add to context
            context_parts.append(doc.page_content)
            
            # Stop if we have enough context
            if len(context_parts) >= 7:
                break
        
        context = "\n\n".join(context_parts)

        # Build sources reference for citation
        sources_text = "\n".join([
            f"[{i+1}] (Page {src['page']}) {src['excerpt'][:150]}..."
            for i, src in enumerate(sources)
        ])
        
        # Build the prompt with citation instructions
        prompt = f"""Answer the following question based ONLY on the provided context. You MUST cite your sources using [1], [2], etc. after each relevant statement.

CONTEXT WITH SOURCES:
{sources_text}

FULL CONTEXT:
{context}

QUESTION: {user_query}

INSTRUCTIONS:
1. CRITICAL: First check if the context actually contains information to answer the question
2. If the context does NOT contain relevant information, respond ONLY with: "Mi dispiace, ma non ho trovato informazioni su questo argomento nei documenti disponibili." (or in English if question is in English)
3. If the context IS relevant, respond in the EXACT same language as the question
4. After EVERY statement that comes from the sources, add a citation like [1], [2], etc.
5. You can cite multiple sources for one statement: [1][2]
6. DO NOT add a "References" or "Riferimenti" section at the end - citations are already inline
7. DO NOT make up information not present in the context
8. DO NOT repeat page numbers at the end - only use [1], [2] etc. in the text
9. Structure your answer with clear paragraphs based on what's in the context
10. ONLY use information explicitly stated in the provided context

EXAMPLE OF GOOD ANSWER:
"L'intelligenza artificiale è un campo di ricerca che mira a creare sistemi intelligenti [1]. Esistono due tipi: intelligenza debole e forte [2][3]."

EXAMPLE OF ANSWER WHEN CONTEXT IS NOT RELEVANT:
"Mi dispiace, ma non ho trovato informazioni su questo argomento nei documenti disponibili."

IMPORTANT: End your answer immediately after the last sentence. Do NOT add references list. Do NOT invent information.

Provide your answer WITH INLINE CITATIONS ONLY (or state that information is not available):"""

        # Get the LLM backend and stream the response (already initialized above)
        
        def generate():
            """Generator function for streaming response tokens."""
            try:
                # First, send LLM info
                yield f"data: {json.dumps({'llm_info': llm_info})}\n\n"
                
                # Then send sources metadata if available
                if include_citations and sources:
                    yield f"data: {json.dumps({'sources': sources})}\n\n"
                
                # Collect the full response for logging
                full_response = ""
                
                # Stream the response tokens
                for token in llm.stream(prompt):
                    full_response += token
                    yield f"data: {json.dumps({'token': token})}\n\n"
                
                # Log the complete response
                print(f"\n{'='*80}")
                print(f"QUESTION: {user_query}")
                print(f"ANSWER: {full_response}")
                if sources:
                    print(create_citation_summary(sources))
                print(f"{'='*80}\n")
                
                # Send end-of-stream marker
                yield f"data: {json.dumps({'done': True})}\n\n"
            except Exception as e:
                error_msg = str(e)
                print(f"\n{'='*80}")
                print(f"ERROR: {error_msg}")
                print(f"{'='*80}\n")
                yield f"data: {json.dumps({'error': error_msg})}\n\n"
        
        return Response(stream_with_context(generate()), mimetype='text/event-stream')
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=False, host='0.0.0.0', port=5000)