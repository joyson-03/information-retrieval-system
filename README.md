# IRS Lab — Assignment 1 Part B

A local Gradio web interface for text preprocessing, Boolean retrieval, permuterm indexing and Levenshtein edit distance. The algorithms are reused from `irs_assignment.py`.

## Run on Windows, macOS or Linux

Install Python 3.10+ (3.11 or 3.12 recommended). Extract the ZIP and open a terminal inside the extracted `IRS_GUI` folder. Then run:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed in the terminal (normally http://127.0.0.1:7860). The app also attempts to open the browser. No NLTK corpus downloads are needed. Keep the terminal running; press Ctrl+C to stop.

## Google Colab

Upload and extract the ZIP, change into the extracted folder, install the requirements, then run:

```python
from app import build_app, THEME, CSS
build_app().launch(share=True, theme=THEME, css=CSS)
```

The share URL is public to anyone who has the link. Do not upload private documents to a public demo.

## Demonstration

- Preprocessing: run the prefilled text, or paste/upload TXT, text-based PDF or DOCX. Inspect each preprocessing stage.
- Boolean retrieval: edit or add documents, import files, or choose a sample query. `cloud AND storage` returns D1 and D4. Operators use NOT > AND > OR precedence.
- Permuterm: `hello` generates six rotations. `he*o` matches. One wildcard is supported.
- Edit distance: `kitten` to `sitting` gives distance 3 and the intermediate operations.

Notes: The pipeline uses Porter stemming and scikit-learn's English stop-word list, not lemmatization. PDF extraction does not perform OCR; DOCX import reads paragraphs. Boolean search uses normalized single-word terms; phrase queries are not supported. Edit distance is case-sensitive and operates on characters. Files stay local with the default launch configuration.
