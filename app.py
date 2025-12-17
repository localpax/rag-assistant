from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from werkzeug.utils import secure_filename
from src.vector_store import get_vector_store
from src.llm.factory import get_llm_backend
from src.ingestion import ingest_file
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

        # Check if document already exists in memory
        vector_store = get_vector_store()
        if vector_store.collection_exists(filename):
            collection_info = vector_store.get_collection_info(filename)
            return jsonify({
                "status": "already_exists",
                "message": f"Document '{filename}' already exists in memory",
                "collection_info": collection_info,
                "filename": filename
            }), 200

        # Trigger ingestion (creates/switches to unique collection)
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
    """Handle chat queries and return streaming LLM responses via Server-Sent Events."""
    try:
        data = request.get_json()
        if not data or "message" not in data:
            return jsonify({"error": "Invalid request payload"}), 400

        user_query = data["message"]

        # Retrieve relevant documents with scores (increased k for better context)
        vector_store = get_vector_store()
        results_with_scores = vector_store.search_with_scores(user_query, k=15)  # More results for comprehensive coverage
        
        # DEBUG: Print all scores
        print(f"\n🔍 DEBUG: Retrieved {len(results_with_scores)} results")
        for i, (doc, score) in enumerate(results_with_scores[:5], 1):
            print(f"  [{i}] Score: {score:.4f} - {doc.page_content[:80]}...")
        print()
        
        # Extract context only (no sources system yet)
        context_parts = []
        seen_content = set()  # To avoid duplicates
        seen_pages = {}  # Track chunks per page for diversity
        
        for doc, score in results_with_scores:
            # ChromaDB uses distance metric: lower = better (0 = identical)
            # Keep all results since k=15 already limits to most relevant
            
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
        
        # Debug: Print context and query
        print(f"\n{'='*80}")
        print(f"USER QUERY: {user_query}")
        print(f"CONTEXT LENGTH: {len(context)} chars")
        print(f"CONTEXT PREVIEW:\n{context[:500]}...")
        print(f"{'='*80}\n")

        # Build the prompt with better structure
        prompt = f"""Answer the following question comprehensively based on the provided context.

    CONTEXT:
    {context}

    QUESTION: {user_query}

    INSTRUCTIONS:
    1. Respond in the EXACT same language as the question above
    2. Read the ENTIRE context carefully - it may contain information across multiple sections
    3. Start with a GENERAL definition or overview of the main topic
    4. Then provide specific details, types, categories, or examples found in the context
    5. Structure your answer with clear paragraphs, avoiding circular definitions
    6. Include ALL relevant concepts mentioned in the context, not just one aspect
    7. Use complete sentences with proper explanations

    Provide a well-structured, comprehensive answer:"""

        # Get the LLM backend and stream the response
        llm = get_llm_backend()
        
        def generate():
            """Generator function for streaming response tokens."""
            try:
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
    app.run(debug=True)