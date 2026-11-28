"""IRS - Gradio interface. Run: python app.py"""
from pathlib import Path

import gradio as gr
from docx import Document
from pypdf import PdfReader
from nltk.metrics.distance import edit_distance_align
from irs_assignment import (preprocess, inverted_index, boolean_query,
                            permuterm_index, transform_word,
                            wordpunct_tokenize, ENGLISH_STOP_WORDS)

SAMPLE_TEXT = 'The students are studying, and the computers are running.'
SAMPLE_DOCS = [
    ['D1', 'Cloud computing provides scalable storage.'],
    ['D2', 'Cloud computing supports virtual machines.'],
    ['D3', 'Machine learning uses data.'],
    ['D4', 'Cloud storage uses data.'],
]

def read_file(path):
    p = Path(path)
    if p.suffix.lower() == '.txt':
        return p.read_text(encoding='utf-8-sig', errors='replace')
    if p.suffix.lower() == '.pdf':
        return '\n'.join(page.extract_text() or '' for page in PdfReader(p).pages)
    if p.suffix.lower() == '.docx':
        return '\n'.join(para.text for para in Document(p).paragraphs)
    raise ValueError('Choose a TXT, PDF or DOCX file.')

def load_text(path):
    if not path:
        raise gr.Error('Select a file first.')
    try:
        result = read_file(path)
        if not result.strip():
            raise ValueError('No extractable text. Scanned PDFs require OCR first.')
        return result
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

def process_text(text):
    if not text or not text.strip():
        raise gr.Error('Enter text or load a document first.')
    lower = text.lower()
    raw = wordpunct_tokenize(lower)
    alpha = [t for t in raw if t.isalpha()]
    filtered = [t for t in alpha if t not in ENGLISH_STOP_WORDS]
    final = preprocess(text)
    rows = [['Lowercasing', lower], ['Tokenization', repr(raw)],
            ['Remove non-alphabetic tokens', repr(alpha)],
            ['Stop-word removal', repr(filtered)], ['Porter stemming', repr(final)]]
    return (f'**{len(raw)}** raw tokens · **{len(alpha)-len(filtered)}** stop words removed · '
            f'**{len(final)}** normalized tokens', repr(final), rows)

def parse_docs(rows):
    docs = {}
    for row in rows or []:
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

def run_query(rows, query):
    docs = parse_docs(rows)
    if not query or not query.strip():
        raise gr.Error('Enter a Boolean query.')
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
    output = [list(r) for r in (rows or []) if any(str(x or '').strip() for x in r)]
    ids = {str(row[0]).strip() for row in output}
    for file in files:
        try:
            body = read_file(file)
            if not body.strip():
                raise ValueError('No extractable text in ' + Path(file).name)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        name = Path(file).stem
        doc_id = name
        n = 2
        while doc_id in ids:
            doc_id = f'{name}_{n}'
            n += 1
        ids.add(doc_id)
        output.append([doc_id, body])
    return output

def run_permuterm(word, pattern):
    word = (word or '').strip().lower()
    pattern = (pattern or '').strip().lower()
    if not word.isalpha():
        raise gr.Error('Enter a single alphabetic word.')
    index = permuterm_index(word)
    if not pattern:
        message = 'Enter a wildcard pattern to test the index (optional).'
    elif pattern.count('*') != 1 or not all(c.isalpha() or c == '*' for c in pattern):
        raise gr.Error('Use a single wildcard *, e.g. he*o, *lo or hel*.')
    else:
        left, right = pattern.split('*')
        prefix = right + '$' + left
        matches = any(key.startswith(prefix) for key in index)
        message = f'Rotated query prefix: {prefix}\nMatch: {"YES" if matches else "NO"}'
    return f'**{len(index)} rotations** · {len(word)} letters + end marker ($)', [[i, k, v] for i, (k, v) in enumerate(index.items(), 1)], message

def run_edit(source, target):
    source, target = source or '', target or ''
    if len(source) > 250 or len(target) > 250:
        raise gr.Error('Use at most 250 characters per input.')
    distance, steps = transform_word(source, target)
    operations = [[0, source or '∅', 'Initial word']]
    alignment = edit_distance_align(source, target)
    k = 1
    for (i,j), (ni,nj) in zip(alignment, alignment[1:]):
        if ni == i:
            action = f'Insert {target[j]!r} at position {j+1}'
        elif nj == j:
            action = f'Delete {source[i]!r} at position {j+1}'
        elif source[i] != target[j]:
            action = f'Substitute {source[i]!r} with {target[j]!r} at position {j+1}'
        else:
            continue
        operations.append([k, steps[k] or '∅', action]); k += 1
    return distance, ' → '.join(s or '∅' for s in steps), operations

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

def build_app():
    with gr.Blocks(title='Information Retrieval System', analytics_enabled=False) as app:
        gr.HTML('''<header id="hero"><div class="eyebrow">INFORMATION RETRIEVAL SYSTEM</div><h1>IRS</h1><p>Explore four core information retrieval algorithms in one interactive workspace.</p><p>Python · NLTK · scikit-learn</p></header>''')
        with gr.Tabs():
            with gr.Tab('01 · Text preprocessing'):
                gr.Markdown('### Normalize raw text\nInspect every stage from tokenization to stemming.')
                with gr.Row():
                    with gr.Column(scale=1, elem_classes='panel'):
                        text = gr.Textbox(value=SAMPLE_TEXT, label='Input text', lines=8)
                        file = gr.File(label='Load a document (optional)', file_types=['.txt','.pdf','.docx'], type='filepath')
                        load = gr.Button('Load document text')
                        process = gr.Button('Run preprocessing', variant='primary')
                        reset = gr.Button('Restore sample')
                    with gr.Column(scale=2, elem_classes='panel'):
                        summary = gr.Markdown('Run preprocessing to see the token counts.', elem_classes='metric')
                        normalized = gr.Textbox(label='Normalized tokens', lines=3, interactive=False, buttons=["copy"])
                        stages = gr.Dataframe(headers=['Stage','Result'], datatype='str', interactive=False, wrap=True, column_widths=['29%','71%'])
                load.click(load_text, file, text)
                process.click(process_text, text, [summary, normalized, stages], api_name='preprocess')
                reset.click(lambda: (SAMPLE_TEXT, None, 'Run preprocessing to see the token counts.', '', []), outputs=[text,file,summary,normalized,stages])
            with gr.Tab('02 · Boolean retrieval'):
                gr.Markdown('### Search a document collection\nEdit the collection or import files. Query operators: NOT > AND > OR. Parentheses override precedence.')
                with gr.Row():
                    with gr.Column(scale=1, elem_classes='panel'):
                        docs = gr.Dataframe(value=SAMPLE_DOCS, headers=['Document ID','Document text'], type='array', datatype='str', interactive=True, column_count=2, wrap=True, column_widths=['24%','76%'], label='Document collection (add or edit rows)')
                        with gr.Row():
                            add = gr.Button('Add row'); reset_docs = gr.Button('Restore sample')
                        files = gr.File(label='Import documents (optional)', file_count='multiple', file_types=['.txt','.pdf','.docx'], type='filepath')
                        upload = gr.Button('Add uploaded documents')
                        query = gr.Textbox(value='cloud AND storage', label='Boolean query')
                        examples = gr.Dropdown(['cloud AND storage','cloud OR learning','cloud AND NOT storage','(cloud OR learning) AND data'], label='Sample queries', value=None)
                        search = gr.Button('Search documents', variant='primary')
                    with gr.Column(scale=1, elem_classes='panel'):
                        status = gr.Markdown('Run a query to retrieve documents.', elem_classes='metric')
                        hits = gr.Dataframe(headers=['Document ID','Matching text'], datatype='str', label='Retrieved documents', wrap=True, interactive=False, column_widths=['25%','75%'])
                        index = gr.Dataframe(headers=['Normalized term','Posting list','DF'], datatype=['str','str','number'], label='Inverted index', interactive=False, show_search='search', max_height=380)
                add.click(lambda rows: list(rows or []) + [['','']], docs, docs)
                reset_docs.click(lambda: (SAMPLE_DOCS, None, 'cloud AND storage', None, 'Run a query to retrieve documents.', [], []), outputs=[docs,files,query,examples,status,hits,index])
                upload.click(upload_docs,[files, docs],docs)
                examples.change(lambda q: q or 'cloud AND storage', examples, query)
                search.click(run_query,[docs,query],[status,hits,index], api_name='boolean_search')
                query.submit(run_query,[docs,query],[status,hits,index])
            with gr.Tab('03 · Permuterm index'):
                gr.Markdown('### Generate cyclic word rotations\nAppend the end marker $ and rotate the marked word to support single-wildcard search.')
                with gr.Row():
                    with gr.Column(scale=1, elem_classes='panel'):
                        word = gr.Textbox(value='hello', label='Input word')
                        pattern = gr.Textbox(value='he*o', label='Wildcard query (optional)')
                        generate = gr.Button('Generate permuterm index', variant='primary')
                        gr.Markdown('Examples: `he*o`, `*lo`, `hel*`, `*`.')
                    with gr.Column(scale=2, elem_classes='panel'):
                        rotation_count = gr.Markdown('Generate an index to view its rotations.', elem_classes='metric')
                        rotations = gr.Dataframe(headers=['No.','Rotation','Original word'], datatype=['number','str','str'], interactive=False)
                        wildcard = gr.Textbox(label='Wildcard test', lines=2, interactive=False)
                generate.click(run_permuterm,[word,pattern],[rotation_count,rotations,wildcard],api_name='permuterm')
            with gr.Tab('04 · Edit distance'):
                gr.Markdown('### Transform one word into another\nCalculate Levenshtein distance using insertions, deletions and substitutions, each with unit cost.')
                with gr.Row():
                    with gr.Column(scale=1, elem_classes='panel'):
                        source = gr.Textbox(value='kitten',label='Source word')
                        target = gr.Textbox(value='sitting',label='Target word')
                        swap = gr.Button('Swap source and target')
                        compute = gr.Button('Calculate edit distance',variant='primary')
                        gr.Markdown('Case-sensitive. Empty inputs are supported.')
                    with gr.Column(scale=2, elem_classes='panel'):
                        distance = gr.Number(label='Minimum edit distance', interactive=False, precision=0)
                        path = gr.Textbox(label='Transformation path', lines=3, interactive=False, buttons=["copy"])
                        operations = gr.Dataframe(headers=['Step','Current word','Operation'], datatype=['number','str','str'], interactive=False, wrap=True, column_widths=['12%','33%','55%'])
                swap.click(lambda a,b:(b,a),[source,target],[source,target])
                compute.click(run_edit,[source,target],[distance,path,operations],api_name='edit_distance')
        gr.HTML('<div id="footer">IRS · Local processing</div>')
    return app

if __name__ == '__main__':
    build_app().launch(theme=THEME, css=CSS, inbrowser=True, share=False, footer_links=[], max_file_size='20mb')
