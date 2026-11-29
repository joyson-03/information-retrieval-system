import streamlit as st
import pandas as pd
from pathlib import Path
from pypdf import PdfReader
from docx import Document

from irs import (
    preprocess,
    inverted_index,
    boolean_query,
    incidence_matrix,
    IncidenceQuery,
    mask_to_docs,
    permuterm_vocabulary,
    permuterm_search,
    transform_word,
    SAMPLE_DOCUMENTS
)

st.set_page_config(
    page_title="Information Retrieval System",
    page_icon="🔍",
    layout="wide"
)

st.title("Information Retrieval System")
st.caption("Interactive Information Retrieval using Python and NLTK")

# Document reader
def read_document(file):
    ext = Path(file.name).suffix.lower()

    if ext == ".txt":
        return file.getvalue().decode("utf-8-sig", errors="replace")

    elif ext == ".pdf":
        return "\n".join(
            page.extract_text() or ""
            for page in PdfReader(file).pages
        )

    elif ext == ".docx":
        return "\n".join(
            p.text for p in Document(file).paragraphs
        )

    raise ValueError("Unsupported file format")


# Sidebar navigation
st.sidebar.title("IRS Techniques")

option = st.sidebar.radio(
    "Select a technique",
    [
        "Text Preprocessing",
        "Boolean Retrieval",
        "Incidence Matrix",
        "Permuterm Index",
        "Edit Distance"
    ]
)

st.sidebar.divider()
st.sidebar.markdown(
    "[GitHub Repository]"
    "(https://github.com/joyson-03/"
    "information-retrieval-system)"
)


# Document collection
def get_documents():
    mode = st.radio(
        "Document source",
        ["Sample Documents", "Custom Documents", "Upload Files"]
    )

    if mode == "Sample Documents":
        docs = dict(SAMPLE_DOCUMENTS)

    elif mode == "Custom Documents":
        n = st.number_input(
            "Number of documents",
            min_value=1,
            max_value=50,
            value=4
        )

        docs = {}

        for i in range(int(n)):
            doc_id = f"D{i+1}"
            body = st.text_area(f"Document {doc_id}")

            if body.strip():
                docs[doc_id] = body

    else:
        files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True
        )

        docs = {}

        for i, file in enumerate(files, 1):
            try:
                body = read_document(file)

                if not body.strip():
                    st.warning(f"No extractable text: {file.name}")
                    continue

                docs[f"D{i}"] = body

            except Exception as e:
                st.error(f"{file.name}: {e}")

    with st.expander("View Document Collection"):
        st.dataframe(
            [{"Document": k, "Text": v}
             for k, v in docs.items()],
            hide_index=True
        )

    return docs


# 1. Text Preprocessing
if option == "Text Preprocessing":

    st.header("Text Preprocessing")

    text = st.text_area(
        "Enter text",
        "The students are studying, and the computers are running.",
        height=150
    )

    file = st.file_uploader(
        "Or upload a document",
        type=["pdf", "docx", "txt"]
    )

    if st.button("Preprocess", type="primary"):
        try:
            if file is not None:
                text = read_document(file)

            if not text.strip():
                st.warning("Enter text or upload a readable document.")
            else:
                tokens = preprocess(text)

                st.subheader("Normalized Tokens")
                st.code(str(tokens))

                st.metric("Normalized Token Count", len(tokens))

        except Exception as e:
            st.error(str(e))


# 2. Boolean Retrieval
elif option == "Boolean Retrieval":

    st.header("Boolean Retrieval")

    documents = get_documents()

    query = st.text_input(
        "Enter Boolean Query",
        "cloud AND storage"
    )

    st.caption("Operator precedence: NOT > AND > OR")

    if st.button("Search Documents", type="primary"):

        try:
            if not documents:
                raise ValueError("Add at least one document.")

            index = inverted_index(documents)

            results = boolean_query(
                query, index, documents
            )

            st.subheader("Inverted Index")

            st.dataframe(
                [
                    {
                        "Term": term,
                        "Posting List": ", ".join(sorted(ids))
                    }
                    for term, ids in sorted(index.items())
                ],
                hide_index=True
            )

            st.subheader("Retrieved Documents")

            st.metric("Documents Matched", len(results))

            if results:
                for doc_id in results:
                    st.success(f"{doc_id}: {documents[doc_id]}")
            else:
                st.info("No matching documents.")

        except Exception as e:
            st.error(str(e))


# 3. Incidence Matrix
elif option == "Incidence Matrix":

    st.header("Term-Document Incidence Matrix")

    documents = get_documents()

    query = st.text_input(
        "Enter Boolean Query",
        "cloud AND storage"
    )

    if st.button("Generate Matrix", type="primary"):

        try:
            if not documents:
                raise ValueError("Add at least one document.")

            doc_ids = list(documents)

            index = inverted_index(documents)

            if len(index) * len(doc_ids) > 60000:
                raise ValueError(
                    "Matrix is too large. Use shorter documents."
                )

            matrix = incidence_matrix(index, doc_ids)

            df = pd.DataFrame.from_dict(
                matrix,
                orient="index",
                columns=doc_ids
            )

            df.index.name = "Term"

            st.dataframe(df)

            evaluator = IncidenceQuery(matrix, doc_ids)

            mask = evaluator.evaluate(query)

            results = mask_to_docs(mask, doc_ids)

            st.subheader("Boolean Evaluation")

            st.code(evaluator.vector_expression)

            st.dataframe(
                pd.DataFrame(
                    evaluator.steps,
                    columns=[
                        "Step",
                        "Expression",
                        "Bit Vector",
                        "Documents"
                    ]
                ),
                hide_index=True
            )

            st.success(f"Retrieved Documents: {results}")

        except Exception as e:
            st.error(str(e))


# 4. Permuterm Index
elif option == "Permuterm Index":

    st.header("Permuterm Index")

    words = st.text_input(
        "Enter words separated by spaces",
        "hello help helping world"
    )

    pattern = st.text_input(
        "Wildcard Query (optional)",
        "he*"
    )

    if st.button("Generate Index", type="primary"):

        try:
            vocabulary = words.lower().split()

            if not vocabulary or not all(
                w.isalpha() for w in vocabulary
            ):
                raise ValueError("Enter alphabetic words only.")

            index = permuterm_vocabulary(vocabulary)

            st.metric("Total Rotations", len(index))

            st.dataframe(
                [
                    {
                        "Rotation": rotation,
                        "Original Word": word
                    }
                    for rotation, word in index.items()
                ],
                hide_index=True
            )

            if pattern.strip():
                matches = permuterm_search(pattern, index)

                st.subheader("Wildcard Search Results")
                st.write(matches)

        except Exception as e:
            st.error(str(e))


# 5. Edit Distance
elif option == "Edit Distance":

    st.header("Levenshtein Edit Distance")

    col1, col2 = st.columns(2)

    with col1:
        source = st.text_input("Source Word", "kitten", max_chars=250)

    with col2:
        target = st.text_input("Target Word", "sitting", max_chars=250)

    if st.button("Calculate Edit Distance", type="primary"):

        distance, steps = transform_word(source, target)

        st.metric("Minimum Edit Distance", distance)

        st.subheader("Word Transformation")

        st.code(" → ".join(s or "∅" for s in steps))

        st.dataframe(
            [
                {"Step": i, "Word": word or "∅"}
                for i, word in enumerate(steps)
            ],
            hide_index=True
        )


st.divider()
st.caption(
    "Information Retrieval System | "
    "Python · NLTK · scikit-learn · Streamlit"
)
