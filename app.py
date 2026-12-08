
import hashlib
import math
import streamlit as st

from config import TOP_K
from rag.pdf_processor import extract_text_from_pdf
from rag.chunker import create_chunks
from rag.embeddings import generate_embeddings, get_embedding_model
from rag.vector_store import add_chunks, get_collection, search_chunks
from rag.generator import generate_answer

from rag.vector_store import (
    add_chunks,
    get_collection,
    search_chunks,
    calculate_cosine_similarity
)


st.set_page_config(
    page_title="College Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College Knowledge Assistant")
st.caption(
    "Upload college documents and ask questions using locally running AI."
)


@st.cache_resource
def load_embedding_model():
    return get_embedding_model()


# Load embedding model once
with st.spinner("Loading embedding model..."):
    embedding_model = load_embedding_model()


collection = get_collection()


# Upload section
st.header("1. Upload your documents")

uploaded_files = st.file_uploader(
    "Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if st.button("Process Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:
        processed_count = 0

        for uploaded_file in uploaded_files:

            pdf_bytes = uploaded_file.getvalue()

            document_id = hashlib.sha256(
                pdf_bytes
            ).hexdigest()[:16]

            existing = collection.get(
                where={"document_id": document_id},
                limit=1
            )

            if existing["ids"]:
                st.info(
                    f"{uploaded_file.name} is already processed."
                )
                continue

            try:
                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    pages = extract_text_from_pdf(pdf_bytes)

                    chunks = create_chunks(
                        pages,
                        uploaded_file.name,
                        document_id
                    )

                    texts = [
                        chunk["text"] for chunk in chunks
                    ]

                    embeddings = generate_embeddings(texts)

                    add_chunks(chunks, embeddings)

                    processed_count += 1

                    st.success(
                        f"Processed {uploaded_file.name} "
                        f"({len(chunks)} chunks)"
                    )

            except Exception as error:
                st.error(
                    f"Could not process {uploaded_file.name}: {error}"
                )

        if processed_count:
            st.success(
                f"Successfully processed {processed_count} document(s)."
            )


# Knowledge base information
st.divider()
st.header("2. Knowledge Base")

st.metric(
    "Total stored chunks",
    collection.count()
)


# Vector Database Explorer
st.divider()
st.header("4. Explore Vector Database")

if collection.count() > 0:

    vector_data = collection.get(
        limit=20,
        include=["embeddings", "documents", "metadatas"]
    )

    vector_ids = vector_data["ids"]
    vectors = vector_data["embeddings"]
    documents = vector_data["documents"]
    metadatas = vector_data["metadatas"]

    if vectors is not None and len(vectors) > 0:

        selected_index = st.selectbox(
            "Select a document chunk to inspect",
            options=range(len(vector_ids)),
            format_func=lambda i: (
                f"{metadatas[i]['filename']} | "
                f"Page {metadatas[i]['page']} | "
                f"Chunk {i + 1}"
            )
        )

        selected_vector = vectors[selected_index].tolist()

        st.subheader("Selected Chunk")

        st.write(documents[selected_index])

        st.caption(
            f"Document: {metadatas[selected_index]['filename']} "
            f"| Page: {metadatas[selected_index]['page']}"
        )

        st.divider()

        st.subheader("Embedding Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Vector Dimensions",
            len(selected_vector)
        )

        col2.metric(
            "Minimum Value",
            f"{min(selected_vector):.5f}"
        )

        col3.metric(
            "Maximum Value",
            f"{max(selected_vector):.5f}"
        )

        st.divider()

        st.subheader("Visualising Embedding Values")

        st.caption(
            "Showing the first 32 dimensions of the selected vector."
        )

        st.line_chart(
            selected_vector[:32]
        )

        st.divider()

        st.subheader("Actual Numerical Values")

        st.caption(
            "First 12 dimensions. The complete vector contains "
            "384 values."
        )

        vector_table = [
            {
                "Dimension": index,
                "Embedding Value": round(value, 6)
            }
            for index, value in enumerate(selected_vector[:12])
        ]

        st.dataframe(
            vector_table,
            use_container_width=True,
            hide_index=True
        )

    

        st.divider()

        st.subheader("Compare Two Embeddings")

        if len(vectors) >= 2:

            col1, col2 = st.columns(2)

            with col1:
                first_index = st.selectbox(
                    "Select first chunk",
                    options=range(len(vector_ids)),
                    format_func=lambda i: (
                        f"Chunk {i + 1} - "
                        f"{metadatas[i]['filename']}"
                    ),
                    key="first_vector"
                )

            with col2:
                second_index = st.selectbox(
                    "Select second chunk",
                    options=range(len(vector_ids)),
                    index=1,
                    format_func=lambda i: (
                        f"Chunk {i + 1} - "
                        f"{metadatas[i]['filename']}"
                    ),
                    key="second_vector"
                )

            vector_a = vectors[first_index].tolist()
            vector_b = vectors[second_index].tolist()

            dot_product = sum(
                a * b for a, b in zip(vector_a, vector_b)
            )

            norm_a = math.sqrt(sum(a * a for a in vector_a))
            norm_b = math.sqrt(sum(b * b for b in vector_b))

            if norm_a > 0 and norm_b > 0:

                similarity = dot_product / (norm_a * norm_b)

                st.metric(
                    "Cosine Similarity",
                    f"{similarity:.4f}"
                )

                st.caption(
                    "A higher score indicates greater directional "
                    "similarity between the two embedding vectors. "
                    "This score is not a probability."
                )

                with st.expander("View both selected text chunks"):
                    st.markdown("**First chunk**")
                    st.write(documents[first_index])

                    st.markdown("**Second chunk**")
                    st.write(documents[second_index])

        else:
            st.info(
                "Process at least two chunks to compare embeddings."
            )


        with st.expander("View all 384 dimensions"):

            full_vector_table = [
                {
                    "Dimension": index,
                    "Embedding Value": round(value, 6)
                }
                for index, value in enumerate(selected_vector)
            ]

            st.dataframe(
                full_vector_table,
                use_container_width=True,
                hide_index=True,
                height=400
            )

else:
    st.info(
        "Upload and process PDF documents to explore their embeddings."
    )



# Question and answer section
st.divider()
st.header("3. Ask your question")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What is the minimum attendance requirement?"
)

if st.button("Ask Assistant"):

    if not question.strip():
        st.warning("Please enter a question.")

    elif collection.count() == 0:
        st.warning("Please upload and process documents first.")

    else:
        with st.spinner(
            "Searching documents and generating your answer..."
        ):

            query_embedding = embedding_model.encode(
                [question]
            ).tolist()

            results = search_chunks(
                query_embedding,
                top_k=TOP_K
            )

            # Calculate question-to-chunk similarity
            retrieved_ids = results.get("ids", [[]])[0]

            if retrieved_ids:
                vector_data = collection.get(
                    ids=retrieved_ids,
                    include=["embeddings"]
                )

                chunk_embeddings = vector_data["embeddings"].tolist()

                similarities = calculate_cosine_similarity(
                    query_embedding[0],
                    chunk_embeddings
                )

                results["similarities"] = similarities





            answer = generate_answer(
                question,
                results
            )

        st.subheader("Answer")
        st.write(answer)
        # Question-to-document similarity
        similarities = results.get("similarities", [])

        if similarities:
            st.subheader("Question-to-Document Similarity")

            st.caption(
                "How closely the student's question matches "
                "each retrieved document chunk."
            )

            similarity_data = []

            for index, (document, metadata, score) in enumerate(
                zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    similarities
                ),
                start=1
            ):
                similarity_data.append({
                    "Rank": index,
                    "Document": metadata["filename"],
                    "Page": metadata["page"],
                    "Similarity Score": round(score, 4),
                    "Matched Content": document[:150] + "..."
                })

            st.dataframe(
                similarity_data,
                use_container_width=True,
                hide_index=True
            )

        with st.expander("View retrieved document content"):
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]

            for index, (document, metadata) in enumerate(
                zip(documents, metadatas),
                start=1
            ):
                st.markdown(
                    f"**Source {index}: {metadata['filename']} "
                    f"— Page {metadata['page']}**"
                )

                st.write(document)
                st.divider()


# Sidebar
st.sidebar.title("About this project")

st.sidebar.write(
    "A local Retrieval-Augmented Generation (RAG) application."
)

st.sidebar.write("**LLM:** Ollama – Qwen 3.5 4B")
st.sidebar.write("**Embeddings:** all-MiniLM-L6-v2")
st.sidebar.write("**Vector database:** ChromaDB")
st.sidebar.write("**PDF extraction:** PyMuPDF")

st.sidebar.caption(
    "Documents and vector database are stored locally."
)
