"""IRS Streamlit interface. Run: python -m streamlit run streamlit_app.py

Keep this file next to the existing irs.py and app.py. The original IRS
algorithms are reused; this file adds a presentation and validation layer.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
from docx import Document
from nltk.metrics.distance import edit_distance_align
from pypdf import PdfReader

try:
    import irs
except ImportError as exc:
    irs = None
    CORE_ERROR = str(exc)
else:
    CORE_ERROR = None

SAMPLE_DOCS = {
    "D1": "Cloud computing provides scalable storage.",
    "D2": "Cloud computing supports virtual machines.",
    "D3": "Machine learning uses data.",
    "D4": "Cloud storage uses data.",
}
SAMPLE_QUERIES = ["cloud AND storage", "cloud OR learning",
                  "cloud AND NOT storage", "(cloud OR learning) AND data"]
PAGES = ["01  Text preprocessing", "02  Boolean retrieval",
         "03  Incidence matrix", "04  Permuterm index", "05  Edit distance"]
MAX_MATRIX_CELLS = 60_000
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 500_000
MAX_DOCUMENTS = 100
MAX_COLLECTION_CHARS = 1_000_000
MAX_ROTATIONS = 30_000


# --------------------------- Data and algorithm adapters -------------------
def read_document(upload):
    """Read a Streamlit UploadedFile without depending on its cursor position."""
    data = upload.getvalue()
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Each file must be 20 MB or smaller.")
    suffix = Path(upload.name).suffix.lower()
    if suffix == ".txt":
        body = data.decode("utf-8-sig", errors="replace")
    elif suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("This PDF is password-protected. Upload an unlocked copy.")
        body = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        doc = Document(BytesIO(data))
        body = "\n".join(p.text for p in doc.paragraphs)
    else:
        raise ValueError("Choose a TXT, PDF or DOCX file.")
    if not body.strip():
        raise ValueError("No extractable text. Scanned PDFs require OCR first.")
    if len(body) > MAX_TEXT_CHARS:
        raise ValueError("Document text exceeds 500,000 characters. Use a shorter file.")
    return body


def process_text(text):
    if not text.strip():
        raise ValueError("Enter text or upload a readable document first.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError("Text exceeds 500,000 characters. Use a shorter input.")
    lower = text.lower()
    raw = irs.wordpunct_tokenize(lower)
    alpha = [t for t in raw if t.isalpha()]
    filtered = [t for t in alpha if t not in irs.ENGLISH_STOP_WORDS]
    normalized = irs.preprocess(text)
    if len(filtered) != len(normalized):
        raise ValueError("The preprocessing stages differ from irs.py. Check your core version.")
    return {"original": text, "lower": lower, "raw": raw, "alpha": alpha,
            "filtered": filtered, "normalized": normalized,
            "nonalpha": [t for t in raw if not t.isalpha()],
            "stopwords": [t for t in alpha if t in irs.ENGLISH_STOP_WORDS]}


def parse_documents(rows):
    docs = {}
    for row in rows:
        doc_id, body = ("" if pd.isna(x) else str(x).strip() for x in row)
        if not doc_id and not body:
            continue
        if not doc_id or not body:
            raise ValueError("Each document needs both an ID and non-empty text.")
        if doc_id in docs:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        if len(body) > MAX_TEXT_CHARS:
            raise ValueError(f"Document {doc_id} exceeds the text limit.")
        docs[doc_id] = body
    if not docs:
        raise ValueError("Add at least one document.")
    if len(docs) > MAX_DOCUMENTS:
        raise ValueError(f"Use at most {MAX_DOCUMENTS} documents.")
    if sum(map(len, docs.values())) > MAX_COLLECTION_CHARS:
        raise ValueError("Collection exceeds 1,000,000 characters. Use shorter documents.")
    return docs


def add_uploads(docs, files):
    if not files:
        raise ValueError("Select one or more files first.")
    updated = dict(docs)
    for upload in files:
        try:
            body = read_document(upload)
        except Exception as exc:
            raise ValueError(f"{upload.name}: {exc}") from exc
        name = Path(upload.name).stem or "Document"
        doc_id, n = name, 2
        while doc_id in updated:
            doc_id, n = f"{name}_{n}", n + 1
        updated[doc_id] = body
    return parse_documents(updated.items())


def require_query(query):
    query = query.strip()
    if not query:
        raise ValueError("Enter a Boolean query.")
    if len(query) > 1000:
        raise ValueError("Use a Boolean query of at most 1,000 characters.")
    return query


def boolean_results(docs, query):
    query = require_query(query)
    index = irs.inverted_index(docs)
    hits = irs.boolean_query(query, index, docs)
    postings = pd.DataFrame(
        [(t, ", ".join(sorted(ids)), len(ids)) for t, ids in sorted(index.items())],
        columns=["Normalized term", "Posting list", "DF"])
    return hits, postings


def incidence_results(docs, query):
    query = require_query(query)
    doc_ids = list(docs)
    index = irs.inverted_index(docs)
    if len(index) * len(doc_ids) > MAX_MATRIX_CELLS:
        raise ValueError("Matrix is too large (60,000 cells max). Use fewer or shorter documents.")
    matrix = irs.incidence_matrix(index, doc_ids)
    labels = irs.term_labels(docs)
    terms = sorted(matrix, key=lambda t: (labels.get(t, t), t))
    # Unique metadata names even if a user names a document 'Term'.
    name = "Term"
    while name in doc_ids:
        name += " (label)"
    normalized_name = "Normalized term"
    while normalized_name in doc_ids or normalized_name == name:
        normalized_name += " (stem)"
    frame = pd.DataFrame([[labels.get(t, t), t, *matrix[t]] for t in terms],
                         columns=[name, normalized_name, *doc_ids])
    evaluator = irs.IncidenceQuery(matrix, doc_ids)
    mask = evaluator.evaluate(query)
    hits = irs.mask_to_docs(mask, doc_ids)
    steps = pd.DataFrame(evaluator.steps,
                         columns=["Step", "Expression", "Bit vector", "Documents"])
    vectors = pd.DataFrame(list(evaluator.term_vectors.items()),
                           columns=["Query term", "Bit vector"])
    cells = len(matrix) * len(doc_ids)
    ones = sum(sum(row) for row in matrix.values())
    expected = irs.boolean_query(query, index, docs)
    return {"frame": frame, "steps": steps, "vectors": vectors,
            "expression": evaluator.vector_expression, "mask": irs.mask_to_bits(mask, len(doc_ids)),
            "hits": hits, "expected": expected, "matches": set(hits) == set(expected),
            "terms": len(matrix), "cells": cells, "ones": ones, "doc_ids": doc_ids}


def permuterm_results(text, pattern):
    words = list(dict.fromkeys(text.lower().split()))
    pattern = pattern.strip().lower()
    if not words or not all(w.isalpha() for w in words):
        raise ValueError("Enter alphabetic words separated by spaces.")
    if sum(len(w) + 1 for w in words) > MAX_ROTATIONS or any(len(w) > 250 for w in words):
        raise ValueError("Use shorter words or a smaller vocabulary (30,000 rotations max).")
    if len(pattern) > 250:
        raise ValueError("Wildcard pattern must be 250 characters or fewer.")
    index = irs.permuterm_vocabulary(words)
    rotations = pd.DataFrame([(i, rotation, word) for i, (rotation, word) in enumerate(index.items(), 1)],
                             columns=["No.", "Rotation", "Original word"])
    hits = irs.permuterm_search(pattern, index) if pattern else None
    lookup = irs.permuterm_lookup_text(pattern) if pattern else None
    return words, rotations, hits, lookup


def edit_results(source, target):
    if len(source) > 250 or len(target) > 250:
        raise ValueError("Use at most 250 characters per input.")
    distance, steps = irs.transform_word(source, target)
    operations = [(0, source or "∅", "Initial word", "—")]
    counts = Counter()
    alignment = edit_distance_align(source, target)
    k = 1
    for (i, j), (ni, nj) in zip(alignment, alignment[1:]):
        # j is the current-word cursor after previous edits.
        if ni == i:
            kind, action = "Insertion", f"Insert {target[j]!r} at position {j + 1}"
        elif nj == j:
            kind, action = "Deletion", f"Delete {source[i]!r} at position {j + 1}"
        elif source[i] != target[j]:
            kind, action = "Substitution", f"Replace {source[i]!r} with {target[j]!r} at position {j + 1}"
        else:
            continue
        counts[kind] += 1
        operations.append((k, steps[k] or "∅", action, kind))
        k += 1
    if k - 1 != distance or steps[-1] != target:
        raise ValueError("Edit alignment does not match the core transformation. Check irs.py.")
    return distance, steps, pd.DataFrame(operations, columns=["Step", "Current word", "Operation", "Type"]), counts


def distance_matrix(source, target):
    # Optional pedagogical DP table; does not replace the core algorithm.
    dp = [list(range(len(target) + 1))]
    for i, a in enumerate(source, 1):
        row = [i]
        for j, b in enumerate(target, 1):
            row.append(min(dp[-1][j] + 1, row[-1] + 1, dp[-1][j - 1] + (a != b)))
        dp.append(row)
    # Position labels prevent duplicate columns for repeated characters.
    return pd.DataFrame(dp, index=["0: ∅"] + [f"{i}: {c}" for i, c in enumerate(source, 1)],
                        columns=["0: ∅"] + [f"{j}: {c}" for j, c in enumerate(target, 1)])


# --------------------------- Streamlit presentation -----------------------
def main():
    import streamlit as st

    st.set_page_config(page_title="IRS | Information Retrieval System", page_icon="🔎", layout="wide")
    if CORE_ERROR:
        st.error(f"Could not import irs.py: {CORE_ERROR}. Keep streamlit_app.py beside irs.py and install requirements.txt.")
        st.stop()
    required = ("PREPROCESS_SAMPLES", "ENGLISH_STOP_WORDS", "wordpunct_tokenize", "preprocess",
                "inverted_index", "boolean_query", "incidence_matrix", "term_labels", "IncidenceQuery",
                "mask_to_docs", "mask_to_bits", "permuterm_vocabulary", "permuterm_search",
                "permuterm_lookup_text", "transform_word")
    missing = [name for name in required if not hasattr(irs, name)]
    if missing:
        st.error("Your irs.py is missing: " + ", ".join(missing) + ". Use the updated core file from your repository.")
        st.stop()

    st.session_state.setdefault("irs_docs", dict(SAMPLE_DOCS))
    st.session_state.setdefault("irs_doc_revision", 0)
    with st.sidebar:
        st.title("IRS Workspace")
        st.caption("INFORMATION RETRIEVAL SYSTEM")
        page = st.radio("Choose a technique", PAGES, label_visibility="visible")
        st.divider()
        st.metric("Shared documents", len(st.session_state.irs_docs))
        st.caption("Boolean retrieval and the incidence matrix use the same saved collection.")
        st.markdown("[Source code on GitHub](https://github.com/joyson-03/information-retrieval-system)")
        st.caption("Python · NLTK · scikit-learn · Streamlit")

    st.title("Information Retrieval System")
    st.caption("An interactive workspace for text normalization, retrieval, indexing and string matching.")
    st.divider()

    def table(frame, *, index=False):
        st.dataframe(frame, hide_index=not index, use_container_width=True)

    def csv_button(frame, filename, key):
        st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                           file_name=filename, mime="text/csv", key=key)

    def metrics(items):
        for column, (label, value) in zip(st.columns(len(items)), items):
            column.metric(label, value)

    def run_result(key, signature, label, compute):
        """Keep output during reruns; never display output for changed inputs."""
        if st.button(label, type="primary", key=f"run_{key}", use_container_width=True):
            try:
                st.session_state[f"result_{key}"] = (signature, compute())
            except Exception as exc:
                st.session_state.pop(f"result_{key}", None)
                st.error(str(exc) or type(exc).__name__)
        previous = st.session_state.get(f"result_{key}")
        if previous is not None and previous[0] == signature:
            return previous[1]
        if previous is not None:
            st.info("Inputs changed. Run again to refresh the results.")
        else:
            st.caption("Run the operation to display the results.")
        return None

    def save_collection(docs, message):
        st.session_state.irs_docs = docs
        st.session_state.irs_doc_revision += 1
        st.session_state.irs_flash = message
        st.rerun()

    def collection():
        docs = st.session_state.irs_docs
        rev = st.session_state.irs_doc_revision
        if "irs_flash" in st.session_state:
            st.success(st.session_state.pop("irs_flash"))
        with st.expander(f"Document collection · {len(docs)} saved documents", expanded=True):
            st.caption("Edit or add rows, then click Save collection. Both retrieval modules use the saved rows.")
            # An explicit save prevents unsaved widget edits being mistaken for indexed data.
            with st.form(f"collection_form_{rev}"):
                edited = st.data_editor(pd.DataFrame(list(docs.items()), columns=["Document ID", "Document text"]),
                                        num_rows="dynamic", hide_index=True, use_container_width=True,
                                        column_config={"Document ID": st.column_config.TextColumn(width="small"),
                                                       "Document text": st.column_config.TextColumn(width="large")},
                                        key=f"collection_editor_{rev}")
                save = st.form_submit_button("Save collection", type="primary")
            if save:
                try:
                    updated = parse_documents(edited.itertuples(index=False, name=None))
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    save_collection(updated, "Document collection saved.")
            uploads = st.file_uploader("Import TXT, PDF or DOCX documents", type=["txt", "pdf", "docx"],
                                       accept_multiple_files=True, key=f"collection_files_{rev}")
            a, b = st.columns(2)
            if a.button("Add uploaded documents", key=f"import_{rev}", use_container_width=True):
                try:
                    updated = add_uploads(docs, uploads)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    save_collection(updated, f"Imported {len(uploads)} document(s).")
            if b.button("Restore sample documents", key=f"reset_{rev}", use_container_width=True):
                save_collection(dict(SAMPLE_DOCS), "Sample collection restored.")
            st.caption("Active document IDs: " + ", ".join(docs))
        return docs

    def query_input(key):
        qkey = f"query_{key}"
        st.session_state.setdefault(qkey, SAMPLE_QUERIES[0])
        sample_key = f"sample_query_{key}"
        def load_sample():
            sample = st.session_state.get(sample_key)
            if sample:
                st.session_state[qkey] = sample
        st.selectbox("Example queries", SAMPLE_QUERIES, index=None, placeholder="Choose an example",
                     key=sample_key, on_change=load_sample)
        query = st.text_input("Boolean query", key=qkey, max_chars=1000,
                              help="Use AND, OR, NOT and parentheses. Terms are normalized before matching.")
        st.caption("Precedence: NOT > AND > OR. Parentheses override precedence.")
        return query

    def show_hits(docs, hits, key):
        st.subheader("Retrieved documents")
        if not hits:
            st.info("No documents match this query.")
        else:
            st.success(", ".join(hits))
            for doc_id in hits:
                with st.expander(f"{doc_id} · View document", expanded=len(hits) <= 3):
                    st.text(docs[doc_id])
        frame = pd.DataFrame([(d, docs[d]) for d in hits], columns=["Document ID", "Matching text"])
        csv_button(frame, "retrieved_documents.csv", f"hits_{key}")

    # 01: all five preprocessing stages, with full output, not just final tokens.
    if page == PAGES[0]:
        st.header("01 · Text preprocessing")
        st.caption("Follow each stage of normalization using the same Porter-stemming pipeline as irs.py.")
        left, right = st.columns([1, 2], gap="large")
        with left:
            st.subheader("Input")
            mode = st.radio("Input source", ["Built-in example", "Enter your own text", "Upload document"])
            upload = None
            if mode == "Built-in example":
                title = st.selectbox("Sample document", [t for t, _ in irs.PREPROCESS_SAMPLES])
                text = dict(irs.PREPROCESS_SAMPLES)[title]
                st.text_area("Sample text", text, disabled=True, height=150, key=f"preview_{title}")
            elif mode == "Enter your own text":
                text = st.text_area("Enter text", irs.PREPROCESS_SAMPLES[0][1], height=200,
                                    max_chars=MAX_TEXT_CHARS, key="custom_preprocess")
            else:
                text = ""
                upload = st.file_uploader("Choose a document", type=["txt", "pdf", "docx"], key="pre_file")
                st.caption("20 MB maximum. Scanned PDFs need OCR before upload.")
            signature = (mode, sha256(upload.getvalue()).hexdigest(), upload.name) if upload else (mode, text)
            def compute():
                if mode == "Upload document" and upload is None:
                    raise ValueError("Choose a document first.")
                return process_text(read_document(upload) if upload is not None else text)
            result = run_result("pre", signature, "Run preprocessing", compute)
        with right:
            st.subheader("Processing results")
            if result is None:
                st.info("Choose a sample, enter text or upload a file, then run preprocessing.")
            else:
                r = result
                metrics([("Raw tokens", len(r["raw"])), ("Stop words removed", len(r["stopwords"])),
                         ("Final tokens", len(r["normalized"]))])
                st.markdown("**Normalized tokens**")
                st.code(repr(r["normalized"]), language=None, wrap_lines=True)
                if not r["normalized"]:
                    st.warning("No indexable tokens remain after preprocessing.")
                stages = [("1. Lowercasing", r["lower"], "—"),
                          ("2. Tokenization", repr(r["raw"]), len(r["raw"])),
                          ("3. Remove non-alphabetic tokens", repr(r["alpha"]), len(r["alpha"])),
                          ("4. Stop-word removal", repr(r["filtered"]), len(r["filtered"])),
                          ("5. Porter stemming", repr(r["normalized"]), len(r["normalized"]))]
                st.subheader("All five stages")
                summary = pd.DataFrame([(name, str(count), output) for name, output, count in stages],
                                       columns=["Stage", "Tokens", "Result"])
                table(summary)
                for name, output, _ in stages:
                    with st.expander(name, expanded=True):
                        st.code(output, language=None, wrap_lines=True)
                with st.expander("Removed tokens and stemming details"):
                    st.markdown("**Removed non-alphabetic tokens**")
                    st.code(repr(r["nonalpha"]), language=None, wrap_lines=True)
                    st.markdown("**Removed stop words**")
                    st.code(repr(r["stopwords"]), language=None, wrap_lines=True)
                    table(pd.DataFrame(zip(r["filtered"], r["normalized"]), columns=["Before stemming", "After stemming"]))
                report = "Original text:\n" + r["original"] + "\n\n" + "\n\n".join(f"{name}\n{output}" for name, output, _ in stages)
                report += "\n\nRemoved non-alphabetic tokens: " + repr(r["nonalpha"]) + "\nRemoved stop words: " + repr(r["stopwords"])
                st.download_button("Download preprocessing report", report.encode("utf-8"),
                                   "preprocessing_report.txt", "text/plain", key="pre_report")

    # 02 / 03: same saved document collection for both retrieval methods.
    elif page in (PAGES[1], PAGES[2]):
        is_matrix = page == PAGES[2]
        key = "matrix" if is_matrix else "boolean"
        st.header("03 · Term-document incidence matrix" if is_matrix else "02 · Boolean retrieval")
        st.caption("Combine binary term vectors using AND, OR and NOT." if is_matrix else
                   "Search an inverted index and inspect document frequency and matching text.")
        docs = collection()
        left, right = st.columns([1, 2], gap="large")
        with left:
            query = query_input(key)
            signature = (tuple(docs.items()), query)
            result = run_result(key, signature, "Build matrix and evaluate" if is_matrix else "Search documents",
                                lambda: incidence_results(docs, query) if is_matrix else boolean_results(docs, query))
            if is_matrix:
                st.info("1 = term present; 0 = term absent. NOT flips bits, AND keeps common 1s, OR keeps either 1.")
        with right:
            st.subheader("Results")
            if result is None:
                st.caption("Enter a query and run it to see the results.")
            elif not is_matrix:
                hits, postings = result
                metrics([("Documents matched", f"{len(hits)}/{len(docs)}"), ("Indexed terms", len(postings))])
                show_hits(docs, hits, key)
                st.subheader("Inverted index")
                st.caption("DF = document frequency, the number of documents containing the normalized term.")
                table(postings)
                csv_button(postings, "inverted_index.csv", "index_csv")
            else:
                r = result
                metrics([("Terms", r["terms"]), ("Documents", len(docs)),
                         ("Cells set to 1", f'{r["ones"]}/{r["cells"]}')])
                st.subheader("Incidence matrix")
                st.caption("Document order: " + " | ".join(r["doc_ids"]))
                if r["cells"] == 0:
                    st.warning("No indexable terms. Queries containing NOT can still match documents.")
                else:
                    st.caption(f'Matrix density: {r["ones"] / r["cells"]:.1%}')
                table(r["frame"])
                csv_button(r["frame"], "incidence_matrix.csv", "matrix_csv")
                st.subheader("Term vectors")
                table(r["vectors"])
                st.subheader("Step-by-step evaluation")
                table(r["steps"])
                csv_button(r["steps"], "boolean_steps.csv", "steps_csv")
                st.markdown("**Bit-vector expression**")
                st.code(r["expression"], language=None, wrap_lines=True)
                st.markdown("**Final result vector**")
                st.code(r["mask"], language=None, wrap_lines=True)
                if r["matches"]:
                    st.success("Verified: matches the inverted-index Boolean retrieval result.")
                else:
                    st.warning("The two methods disagree. Inverted-index result: " + (", ".join(r["expected"]) or "none"))
                show_hits(docs, r["hits"], key)

    # 04: full rotations, exact/multi-wildcard lookup and downloadable output.
    elif page == PAGES[3]:
        st.header("04 · Permuterm index")
        st.caption("Append the end marker ($), rotate each word and use the rotations for wildcard search.")
        left, right = st.columns([1, 2], gap="large")
        with left:
            st.session_state.setdefault("perm_words", "hello help held world")
            st.session_state.setdefault("perm_pattern", "he*o")
            def load_vocab():
                docs = st.session_state.irs_docs
                vocab = sorted({w for text in docs.values() for w in irs.wordpunct_tokenize(text.lower())
                                if w.isalpha() and w not in irs.ENGLISH_STOP_WORDS})
                st.session_state.perm_words = " ".join(vocab)
            st.button("Use words from saved documents", on_click=load_vocab, use_container_width=True)
            words = st.text_area("Input word(s), separated by spaces", key="perm_words", height=120)
            pattern = st.text_input("Wildcard query (optional)", key="perm_pattern", max_chars=250)
            st.caption("Examples: he*o, *ld, hel*, h*l*o, * or an exact word. Leave blank for rotations only.")
            result = run_result("perm", (words, pattern), "Generate index and search", lambda: permuterm_results(words, pattern))
        with right:
            if result is not None:
                vocab, rotations, hits, lookup = result
                metrics([("Unique words", len(vocab)), ("Cyclic rotations", len(rotations)),
                         ("Matching words", len(hits) if hits is not None else "—")])
                st.subheader("Wildcard search")
                if hits is None:
                    st.info("No wildcard query entered. Index rotations are shown below.")
                else:
                    st.text(lookup)
                    if hits:
                        st.success("Matching words: " + ", ".join(hits))
                    else:
                        st.info("No indexed words match the pattern.")
                st.caption("Indexed vocabulary: " + ", ".join(vocab))
                st.subheader("Permuterm rotations")
                table(rotations)
                csv_button(rotations, "permuterm_index.csv", "perm_csv")
            else:
                st.info("Generate an index to inspect all rotations and wildcard results.")

    # 05: complete edit-operation trace and optional dynamic-programming table.
    elif page == PAGES[4]:
        st.header("05 · Levenshtein edit distance")
        st.caption("Insertions, deletions and substitutions each cost one. Inputs are case-sensitive; empty strings are valid.")
        left, right = st.columns([1, 2], gap="large")
        with left:
            st.session_state.setdefault("edit_source", "kitten")
            st.session_state.setdefault("edit_target", "sitting")
            pairs = getattr(irs, "SAMPLE_WORD_PAIRS", [("kitten", "sitting"), ("search", "searched")])
            examples = {f"{a} → {b}": (a, b) for a, b in pairs}
            def load_pair():
                choice = st.session_state.get("edit_example")
                if choice:
                    st.session_state.edit_source, st.session_state.edit_target = examples[choice]
            def swap():
                st.session_state.edit_source, st.session_state.edit_target = st.session_state.edit_target, st.session_state.edit_source
            st.selectbox("Example transformations", list(examples), index=None, placeholder="Choose an example",
                         key="edit_example", on_change=load_pair)
            source = st.text_input("Source word", key="edit_source", max_chars=250)
            target = st.text_input("Target word", key="edit_target", max_chars=250)
            st.button("Swap source and target", on_click=swap, use_container_width=True)
            result = run_result("edit", (source, target), "Calculate edit distance", lambda: edit_results(source, target))
        with right:
            if result is not None:
                distance, steps, operations, counts = result
                metrics([("Minimum distance", distance), ("Insertions", counts["Insertion"]),
                         ("Deletions", counts["Deletion"]), ("Substitutions", counts["Substitution"])])
                st.subheader("Transformation path")
                st.code(" → ".join(w or "∅" for w in steps), language=None, wrap_lines=True)
                st.subheader("Edit operations")
                table(operations)
                csv_button(operations, "edit_operations.csv", "edit_csv")
                if len(source) <= 30 and len(target) <= 30:
                    with st.expander("Dynamic programming distance table"):
                        st.caption("The bottom-right cell gives the minimum distance. Row and column labels include character positions.")
                        table(distance_matrix(source, target), index=True)
                else:
                    st.caption("The optional DP table is available for inputs up to 30 characters each.")
            else:
                st.info("Calculate the distance to view every operation and intermediate word.")

    st.divider()
    st.caption("IRS · Educational implementation · Results are calculated from your inputs, not hardcoded examples.")


if __name__ == "__main__":
    main()
