"""IRS - Gradio interface. Run: python app.py"""
from pathlib import Path

import gradio as gr
import pandas as pd
from docx import Document
from nltk.metrics.distance import edit_distance_align
from pypdf import PdfReader

from irs import (ENGLISH_STOP_WORDS, IncidenceQuery, boolean_query,
                 incidence_matrix, inverted_index, mask_to_bits,
                 mask_to_docs, permuterm_lookup_text, permuterm_search,
                 permuterm_vocabulary, PREPROCESS_SAMPLES, preprocess,
                 term_labels,
                 transform_word, wordpunct_tokenize)

SAMPLE_TEXT = PREPROCESS_SAMPLES[0][1]
SAMPLE_DOCS = [
    ['D1', 'Cloud computing provides scalable storage.'],
    ['D2', 'Cloud computing supports virtual machines.'],
    ['D3', 'Machine learning uses data.'],
    ['D4', 'Cloud storage uses data.'],
]
SAMPLE_QUERIES = ['cloud AND storage', 'cloud OR learning',
                  'cloud AND NOT storage', '(cloud OR learning) AND data']
DEFAULT_QUERY = SAMPLE_QUERIES[0]
FILE_TYPES = ['.txt', '.pdf', '.docx']
MAX_MATRIX_CELLS = 60_000
IDLE_STATUS = 'Run a query to retrieve documents.'
IDLE_MATRIX = 'Build the matrix to see terms against documents.'


# ---------------------------------------------------------------- file input
def read_file(path):
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == '.txt':
        return p.read_text(encoding='utf-8-sig', errors='replace')
    if suffix == '.pdf':
        return '\n'.join(page.extract_text() or '' for page in PdfReader(p).pages)
    if suffix == '.docx':
        return '\n'.join(para.text for para in Document(p).paragraphs)
    raise ValueError('Choose a TXT, PDF or DOCX file.')


def read_nonempty(path):
    body = read_file(path)
    if not body.strip():
        raise ValueError(f'No extractable text in {Path(path).name}. Scanned PDFs require OCR first.')
    return body


def load_text(path):
    if not path:
        raise gr.Error('Select a file first.')
    try:
        return read_nonempty(path)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


# ---------------------------------------------------------- 01 preprocessing
def process_text(text):
    if not text or not text.strip():
        raise gr.Error('Enter text or load a document first.')
    lower = text.lower()
    raw = wordpunct_tokenize(lower)
    alpha = [t for t in raw if t.isalpha()]
    filtered = [t for t in alpha if t not in ENGLISH_STOP_WORDS]
    final = preprocess(text)
    stages = [['Lowercasing', lower],
              ['Tokenization', repr(raw)],
              ['Remove non-alphabetic tokens', repr(alpha)],
              ['Stop-word removal', repr(filtered)],
              ['Porter stemming', repr(final)]]
    summary = (f'**{len(raw)}** raw tokens · **{len(alpha) - len(filtered)}** stop words removed · '
               f'**{len(final)}** normalized tokens')
    return summary, repr(final), stages


# ------------------------------------------------------ 02 boolean retrieval
def parse_docs(rows):
    docs = {}
    for row in rows if rows is not None else []:
        doc_id, body = (str(x or '').strip() for x in row[:2])
        if not doc_id and not body:
            continue
        if not doc_id or not body:
            raise gr.Error('Every document needs an ID and non-empty text.')
        if doc_id in docs:
            raise gr.Error(f'Duplicate document ID: {doc_id}')
        docs[doc_id] = body
    if not docs:
        raise gr.Error('Add at least one document.')
    return docs


def require_query(query):
    if not query or not query.strip():
        raise gr.Error('Enter a Boolean query.')
    return query


def run_query(rows, query):
    docs = parse_docs(rows)
    require_query(query)
    index = inverted_index(docs)
    try:
        hits = boolean_query(query, index, docs)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (f'**{len(hits)} of {len(docs)} documents matched** · {len(index)} indexed terms',
            [[d, docs[d]] for d in hits],
            [[t, ', '.join(sorted(ids)), len(ids)] for t, ids in sorted(index.items())])


def upload_docs(files, rows):
    if not files:
        raise gr.Error('Select one or more documents first.')
    output = [list(r) for r in (rows if rows is not None else [])
              if any(str(x or '').strip() for x in r)]
    ids = {str(row[0]).strip() for row in output}
    for file in files:
        try:
            body = read_nonempty(file)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        name = Path(file).stem
        doc_id, n = name, 2
        while doc_id in ids:
            doc_id, n = f'{name}_{n}', n + 1
        ids.add(doc_id)
        output.append([doc_id, body])
    return output


# ------------------------------------------------------ 03 incidence matrix
def run_incidence(rows, query):
    docs = parse_docs(rows)
    require_query(query)
    doc_ids = list(docs)
    index = inverted_index(docs)
    if len(index) * len(doc_ids) > MAX_MATRIX_CELLS:
        raise gr.Error('The matrix is too large to display. Use fewer or shorter documents.')

    matrix = incidence_matrix(index, doc_ids)
    labels = term_labels(docs)
    names = {term: labels.get(term, term) for term in matrix}
    frame = pd.DataFrame([[names[term], *matrix[term]] for term in sorted(matrix, key=names.get)],
                         columns=['Term', *doc_ids])
    cells = len(matrix) * len(doc_ids)
    ones = sum(sum(bits) for bits in matrix.values())
    summary = (f'**{len(matrix)} terms × {len(doc_ids)} documents** · {ones} of {cells} cells are 1 '
               f'({ones / cells:.0%} filled)')

    evaluator = IncidenceQuery(matrix, doc_ids)
    try:
        mask = evaluator.evaluate(query)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    matched = mask_to_docs(mask, doc_ids)

    try:  # cross-check against the inverted-index implementation from tab 02
        expected = set(boolean_query(query, index, docs))
        check = ('Matches the inverted-index result from Boolean retrieval.' if expected == set(matched)
                 else f'Differs from the Boolean retrieval result ({", ".join(sorted(expected)) or "none"}). '
                      'Check how the two handle this query.')
    except ValueError:
        check = 'Boolean retrieval could not evaluate this query for comparison.'
    vectors = ', '.join(f'{w} = `{v}`' for w, v in evaluator.term_vectors.items())
    result = (f'**Query:** `{query.strip()}`\n\n'
              + (f'**Term vectors:** {vectors}\n\n' if vectors else '')
              + f'Complement the NOT terms, then combine the vectors bit by bit:\n\n'
              f'### `{evaluator.vector_expression}`\n\n'
              f'**{len(matched)} of {len(doc_ids)} documents:** {", ".join(matched) or "none"}\n\n{check}')
    return summary, frame, evaluator.steps, result


# ---------------------------------------------------------- 04 permuterm
def run_permuterm(text, pattern):
    words = (text or '').lower().split()
    pattern = (pattern or '').strip().lower()
    if not words or not all(w.isalpha() for w in words):
        raise gr.Error('Enter one or more alphabetic words, separated by spaces.')
    index = permuterm_vocabulary(words)
    if not pattern:
        message = 'Enter a wildcard pattern to search the index (optional).'
    else:
        try:
            matches = permuterm_search(pattern, index)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        message = (f'{permuterm_lookup_text(pattern)}\n'
                   f'Matching words: {", ".join(matches) or "none"} '
                   f'(the index contains: {", ".join(sorted(set(index.values())))})')
    return (f'**{len(index)} rotations** · {len(words)} word(s), each with the end marker ($)',
            [[i, k, v] for i, (k, v) in enumerate(index.items(), 1)],
            message)


# --------------------------------------------------------- 05 edit distance
def run_edit(source, target):
    source, target = source or '', target or ''
    if len(source) > 250 or len(target) > 250:
        raise gr.Error('Use at most 250 characters per input.')
    distance, steps = transform_word(source, target)
    operations = [[0, source or '∅', 'Initial word']]
    alignment = edit_distance_align(source, target)
    k = 1
    for (i, j), (ni, nj) in zip(alignment, alignment[1:]):
        if ni == i:
            action = f'Insert {target[j]!r} (target position {j + 1})'
        elif nj == j:
            action = f'Delete {source[i]!r} (source position {i + 1})'
        elif source[i] != target[j]:
            action = f'Substitute {source[i]!r} with {target[j]!r} (position {i + 1})'
        else:
            continue  # characters already match: no operation
        operations.append([k, steps[k] or '∅', action])
        k += 1
    return distance, ' → '.join(s or '∅' for s in steps), operations


# --------------------------------------------------------------------- UI
CSS = '''
.gradio-container {max-width: 1240px !important; margin: auto !important;}
#hero {background: linear-gradient(120deg,#10213c,#163d67 65%,#076b73); border-radius: 18px; padding: 28px 32px; color: white; margin-bottom: 10px;}
#hero h1 {font-size: clamp(26px,4vw,38px); line-height:1.15; margin: 8px 0; color: white; letter-spacing:-.04em;}
#hero p {margin: 5px 0; color:#dbeafe; font-size:14px;}
#hero .eyebrow {color:#a5f3fc; font-weight:700; font-size:11px; letter-spacing:.16em;}
.panel {border-radius: 14px !important; padding: 16px !important;}
.metric {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 12px 15px !important; background: var(--background-fill-secondary);}
.tab-nav button {font-weight: 650 !important; padding: 12px 15px !important;}
#footer {text-align:center; opacity:.75; font-size:12px; padding:12px;}
'''
THEME = gr.themes.Soft(primary_hue='teal', secondary_hue='blue', neutral_hue='slate', radius_size='lg')


def tab_preprocessing():
    gr.Markdown('### Normalize raw text\nInspect every stage from tokenization to stemming.')
    idle = 'Run preprocessing to see the token counts.'
    with gr.Row():
        with gr.Column(scale=1, elem_classes='panel'):
            text = gr.Textbox(value=SAMPLE_TEXT, label='Input text', lines=8)
            samples = gr.Dropdown([(f'{i}. {title}', i - 1) for i, (title, _) in enumerate(PREPROCESS_SAMPLES, 1)],
                                  label='Built-in sample documents', value=None)
            file = gr.File(label='Load a document (optional)', file_types=FILE_TYPES, type='filepath')
            load = gr.Button('Load document text')
            process = gr.Button('Run preprocessing', variant='primary')
            reset = gr.Button('Restore sample')
        with gr.Column(scale=2, elem_classes='panel'):
            summary = gr.Markdown(idle, elem_classes='metric')
            normalized = gr.Textbox(label='Normalized tokens', lines=3, interactive=False, buttons=['copy'])
            stages = gr.Dataframe(headers=['Stage', 'Result'], datatype='str', interactive=False,
                                  wrap=True, column_widths=['29%', '71%'])
    load.click(load_text, file, text)
    samples.change(lambda i, current: current if i is None else PREPROCESS_SAMPLES[i][1], [samples, text], text)
    process.click(process_text, text, [summary, normalized, stages], api_name='preprocess')
    reset.click(lambda: (SAMPLE_TEXT, None, None, idle, '', []),
                outputs=[text, file, samples, summary, normalized, stages])


def tab_boolean():
    """Returns the shared document table so later tabs can reuse the same collection."""
    gr.Markdown('### Search a document collection\nEdit the collection or import files. '
                'Query operators: NOT > AND > OR. Parentheses override precedence.')
    with gr.Row():
        with gr.Column(scale=1, elem_classes='panel'):
            docs = gr.Dataframe(value=SAMPLE_DOCS, headers=['Document ID', 'Document text'], type='array',
                                datatype='str', interactive=True, column_count=2, wrap=True,
                                column_widths=['24%', '76%'], label='Document collection (add or edit rows)')
            with gr.Row():
                add = gr.Button('Add row')
                reset_docs = gr.Button('Restore sample')
            files = gr.File(label='Import documents (optional)', file_count='multiple',
                            file_types=FILE_TYPES, type='filepath')
            upload = gr.Button('Add uploaded documents')
            query = gr.Textbox(value=DEFAULT_QUERY, label='Boolean query')
            examples = gr.Dropdown(SAMPLE_QUERIES, label='Sample queries', value=None)
            search = gr.Button('Search documents', variant='primary')
        with gr.Column(scale=1, elem_classes='panel'):
            status = gr.Markdown(IDLE_STATUS, elem_classes='metric')
            hits = gr.Dataframe(headers=['Document ID', 'Matching text'], datatype='str',
                                label='Retrieved documents', wrap=True, interactive=False,
                                column_widths=['25%', '75%'])
            index = gr.Dataframe(headers=['Normalized term', 'Posting list', 'DF'],
                                 datatype=['str', 'str', 'number'], label='Inverted index',
                                 interactive=False, show_search='search', max_height=380)
    add.click(lambda rows: list(rows if rows is not None else []) + [['', '']], docs, docs)
    reset_docs.click(lambda: (SAMPLE_DOCS, None, DEFAULT_QUERY, None, IDLE_STATUS, [], []),
                     outputs=[docs, files, query, examples, status, hits, index])
    upload.click(upload_docs, [files, docs], docs)
    examples.change(lambda q: q or DEFAULT_QUERY, examples, query)
    search.click(run_query, [docs, query], [status, hits, index], api_name='boolean_search')
    query.submit(run_query, [docs, query], [status, hits, index])
    return docs


def tab_incidence(docs):
    gr.Markdown('### Incidence matrix\nRows are normalized terms, columns are the documents from '
                'tab 02, and a cell is **1** when the term occurs in the document. A query is answered '
                'by combining whole rows bit by bit: AND keeps 1s present in both rows, OR keeps 1s '
                'present in either, NOT flips every bit.')
    with gr.Row():
        with gr.Column(scale=1, elem_classes='panel'):
            query = gr.Textbox(value=DEFAULT_QUERY, label='Boolean query')
            examples = gr.Dropdown(SAMPLE_QUERIES, label='Sample queries', value=None)
            build = gr.Button('Build matrix and evaluate query', variant='primary')
            gr.Markdown('Uses the document collection currently shown in tab 02. '
                        'Re-run after editing it.')
        with gr.Column(scale=2, elem_classes='panel'):
            summary = gr.Markdown(IDLE_MATRIX, elem_classes='metric')
            matrix = gr.Dataframe(label='Term-document incidence matrix: element (t, d) is 1 if document d contains term t, and 0 otherwise',
                                  interactive=False, show_search='search', max_height=380)
            steps = gr.Dataframe(headers=['Step', 'Expression', 'Bit vector', 'Documents'], datatype='str',
                                 label='Step by step (one bit per document, in collection order)',
                                 interactive=False, wrap=True, column_widths=['8%', '40%', '20%', '32%'])
            result = gr.Markdown('The result vector appears here.', elem_classes='metric')
    examples.change(lambda q: q or DEFAULT_QUERY, examples, query)
    outputs = [summary, matrix, steps, result]
    build.click(run_incidence, [docs, query], outputs, api_name='incidence_matrix')
    query.submit(run_incidence, [docs, query], outputs)


def tab_permuterm():
    gr.Markdown('### Generate cyclic word rotations\nAppend the end marker $ and rotate the marked word '
                'to support single-wildcard search.')
    with gr.Row():
        with gr.Column(scale=1, elem_classes='panel'):
            word = gr.Textbox(value='hello help held world', label='Input word(s), separated by spaces')
            pattern = gr.Textbox(value='he*o', label='Wildcard query (optional)')
            generate = gr.Button('Generate permuterm index', variant='primary')
            gr.Markdown('Examples: `he*o`, `*ld`, `hel*`, `h*l*o`, `*`.')
        with gr.Column(scale=2, elem_classes='panel'):
            count = gr.Markdown('Generate an index to view its rotations.', elem_classes='metric')
            rotations = gr.Dataframe(headers=['No.', 'Rotation', 'Original word'],
                                     datatype=['number', 'str', 'str'], interactive=False)
            wildcard = gr.Textbox(label='Wildcard search', lines=2, interactive=False)
    generate.click(run_permuterm, [word, pattern], [count, rotations, wildcard], api_name='permuterm')


def tab_edit_distance():
    gr.Markdown('### Transform one word into another\nCalculate Levenshtein distance using insertions, '
                'deletions and substitutions, each with unit cost.')
    with gr.Row():
        with gr.Column(scale=1, elem_classes='panel'):
            source = gr.Textbox(value='kitten', label='Source word')
            target = gr.Textbox(value='sitting', label='Target word')
            swap = gr.Button('Swap source and target')
            compute = gr.Button('Calculate edit distance', variant='primary')
            gr.Markdown('Case-sensitive. Empty inputs are supported.')
        with gr.Column(scale=2, elem_classes='panel'):
            distance = gr.Number(label='Minimum edit distance', interactive=False, precision=0)
            path = gr.Textbox(label='Transformation path', lines=3, interactive=False, buttons=['copy'])
            operations = gr.Dataframe(headers=['Step', 'Current word', 'Operation'],
                                      datatype=['number', 'str', 'str'], interactive=False, wrap=True,
                                      column_widths=['12%', '33%', '55%'])
    swap.click(lambda a, b: (b, a), [source, target], [source, target])
    compute.click(run_edit, [source, target], [distance, path, operations], api_name='edit_distance')


def build_app():
    with gr.Blocks(title='Information Retrieval System', analytics_enabled=False) as app:
        gr.HTML('<header id="hero"><div class="eyebrow">INFORMATION RETRIEVAL SYSTEM</div><h1>IRS</h1>'
                '<p>Explore core information retrieval algorithms in one interactive workspace.</p>'
                '<p>Python · NLTK · scikit-learn</p></header>')
        with gr.Tabs():
            with gr.Tab('01 · Text preprocessing'):
                tab_preprocessing()
            with gr.Tab('02 · Boolean retrieval'):
                docs = tab_boolean()
            with gr.Tab('03 · Incidence matrix'):
                tab_incidence(docs)
            with gr.Tab('04 · Permuterm index'):
                tab_permuterm()
            with gr.Tab('05 · Edit distance'):
                tab_edit_distance()
        gr.HTML('<div id="footer">IRS · Local processing</div>')
    return app


if __name__ == '__main__':
    build_app().launch(theme=THEME, css=CSS, inbrowser=True, share=False,
                       footer_links=[], max_file_size='20mb')
