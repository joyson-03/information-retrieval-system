# Information Retrieval System (IRS)

**An interactive Python application for exploring fundamental information retrieval algorithms.**

Built with Python, NLTK, scikit-learn and Gradio, this project demonstrates how text is normalized, documents are indexed and retrieved, wildcard queries are processed, and words are transformed using minimum edit distance. It includes a browser-based graphical user interface (GUI) and a menu-driven command-line interface (CLI), both supporting user-provided inputs.

## Table of contents

- [Features](#features)
- [Getting started](#getting-started)
- [How the system works](#how-the-system-works)
- [Algorithms and example outputs](#algorithms-and-example-outputs)
- [Libraries and functions](#libraries-and-functions)
- [Project structure](#project-structure)
- [Complexity and limitations](#complexity-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Team and academic context](#team-and-academic-context)

## Features

| Module | Functionality |
| --- | --- |
| Text preprocessing | Lowercasing, tokenization, non-alphabetic token removal, stop-word removal and Porter stemming |
| Boolean retrieval | Dynamic document collections, inverted index, AND / OR / NOT operators, nested parentheses and matching documents |
| Permuterm index | Cyclic rotations of a word and single-wildcard matching in the GUI |
| Edit distance | Levenshtein distance and intermediate word transformations with insertion, deletion and substitution |
| Graphical interface | Four dedicated tabs, editable inputs, result tables and TXT / PDF / DOCX import for preprocessing and Boolean retrieval |
| Command-line interface | Interactive menu; multiple Boolean queries against the same index without re-entering documents |

## Getting started

### Prerequisites

- Python 3.10 or later (3.11 or 3.12 recommended)
- Git (if cloning the repository)
- A terminal or an IDE such as Visual Studio Code

### 1. Download the project

On the GitHub repository page, select **Code → Download ZIP**, extract the archive, and open the extracted folder in a terminal. Alternatively, clone the project using the HTTPS URL under **Code**:

```bash
git clone <repository-https-url>
cd <repository-folder>
```

Replace the placeholders with your repository URL and folder name.

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The requirements file includes Gradio, NLTK, scikit-learn, PyPDF and python-docx. No additional NLTK corpus downloads are required.

### 3. Run the GUI

```bash
python app.py
```

The application opens in your default browser. If it does not open automatically, use the local URL displayed in the terminal (typically `http://127.0.0.1:7860`). The port may differ if the default port is occupied. Keep the terminal running while using the app; press `Ctrl+C` to stop it.

### 4. Run the CLI

```bash
python irs.py
```

```text
===== INFORMATION RETRIEVAL SYSTEM =====
1. Text preprocessing
2. Boolean retrieval
3. Permuterm index
4. Edit distance
5. Exit
Enter your choice:
```

Select a technique and enter the requested inputs. The program returns to the main menu after a task; in Boolean retrieval, press Enter without a query to return to the menu.

## How the system works

```mermaid
flowchart TD
    A[User input] --> B[GUI or CLI]
    B --> C[Text preprocessing]
    B --> D[Boolean retrieval]
    B --> E[Permuterm index]
    B --> F[Edit distance]
    C --> G[Normalized tokens]
    D --> H[Preprocess documents and build inverted index]
    H --> I[Evaluate Boolean query]
    I --> J[Matching documents]
    E --> K[Generate cyclic rotations]
    K --> L[Rotations and optional GUI wildcard test]
    F --> M[Levenshtein distance and alignment]
    M --> N[Distance and transformation path]
```

The four modules can be executed independently. Boolean retrieval reuses text preprocessing to normalize both documents and search terms. Permuterm indexing and edit distance demonstrate techniques relevant to wildcard search and spelling correction, rather than automatically modifying Boolean queries.

## Algorithms and example outputs

### 1. Text preprocessing

Text preprocessing converts unstructured text into normalized tokens suitable for indexing and retrieval. The same normalization applied to documents is also used for individual Boolean query terms.

**Processing steps**

1. Convert all characters to lowercase with `lower()`.
2. Split text into tokens using NLTK's `wordpunct_tokenize()`.
3. Retain alphabetic tokens using `isalpha()` (this removes punctuation and numeric tokens).
4. Remove common English stop words using `ENGLISH_STOP_WORDS`.
5. Reduce the remaining tokens to stems using NLTK's `PorterStemmer`.

**Example input**

```text
The students are studying, and the computers are running.
```

| Stage | Result |
| --- | --- |
| Lowercasing | `the students are studying, and the computers are running.` |
| Tokenization | `['the', 'students', 'are', 'studying', ',', 'and', 'the', 'computers', 'are', 'running', '.']` |
| Alphabetic tokens | `['the', 'students', 'are', 'studying', 'and', 'the', 'computers', 'are', 'running']` |
| Stop-word removal | `['students', 'studying', 'computers', 'running']` |
| Porter stemming | `['student', 'studi', 'comput', 'run']` |

**Example CLI output**

```text
Enter your choice: 1
Enter text: The students are studying, and the computers are running.
Normalized tokens: ['student', 'studi', 'comput', 'run']
```

**More examples**

| Input | Normalized tokens |
| --- | --- |
| Information Retrieval SYSTEMS retrieve relevant documents. | `['inform', 'retriev', 'system', 'retriev', 'relev', 'document']` |
| Cats, dogs and birds are playing in the gardens! | `['cat', 'dog', 'bird', 'play', 'garden']` |
| Python 3.12 supports programming, testing and debugging. | `['python', 'support', 'program', 'test', 'debug']` |

**GUI:** Open **Text preprocessing**, enter text or load a document, and click **Run preprocessing**. The GUI displays intermediate stages and token counts.

**Application:** Document indexing, query normalization and reducing differences between inflected words. A stem is not necessarily a valid dictionary word (for example, `studi`).

### 2. Boolean retrieval

The Boolean retrieval model represents documents as sets of normalized terms and retrieves documents satisfying a Boolean expression. It returns matching documents rather than relevance-ranked results.

An **inverted index** maps each term to a set of document IDs (its posting list). Instead of scanning every document for each query, the program looks up these sets and combines them.

| Operator | Set operation | Meaning |
| --- | --- | --- |
| `AND` | Intersection (`&`) | Documents containing both terms |
| `OR` | Union (`\|`) | Documents containing either or both terms |
| `NOT` | Set difference (`-`) | Documents not containing the specified term or expression |

Operator precedence is **NOT > AND > OR**. Parentheses override precedence. The query is evaluated using a recursive precedence-based parser.

**Example document collection**

```text
Enter number of documents: 4
Enter document D1: Cloud computing provides scalable storage.
Enter document D2: Cloud computing supports virtual machines.
Enter document D3: Machine learning uses data.
Enter document D4: Cloud storage uses data.
```

**Generated inverted index**

```text
cloud: ['D1', 'D2', 'D4']
comput: ['D1', 'D2']
data: ['D3', 'D4']
learn: ['D3']
machin: ['D2', 'D3']
provid: ['D1']
scalabl: ['D1']
storag: ['D1', 'D4']
support: ['D2']
use: ['D3', 'D4']
virtual: ['D2']
```

**Example query output**

```text
Enter Boolean query: cloud AND storage
Retrieved documents: ['D1', 'D4']
D1: Cloud computing provides scalable storage.
D4: Cloud storage uses data.
```

**More query examples**

| Query | Retrieved document IDs | Explanation |
| --- | --- | --- |
| `cloud AND storage` | D1, D4 | Both terms occur |
| `cloud OR learning` | D1, D2, D3, D4 | At least one term occurs |
| `NOT cloud` | D3 | Cloud does not occur |
| `cloud AND NOT storage` | D2 | Cloud occurs but storage does not |
| `(cloud OR learning) AND data` | D3, D4 | At least one of the first two terms occurs, and data occurs |

**GUI:** Open **Boolean retrieval**, edit the collection or import files, enter a Boolean query, and click **Search documents**. The matching documents and inverted index appear on the right.

**Application:** Document search, digital libraries and filtering collections with exact Boolean conditions.

### 3. Permuterm index

A permuterm index enables wildcard matching by representing a term through every cyclic rotation of the term with a special end marker (`$`). A word of length `n` generates `n + 1` rotations.

**Algorithm**

1. Append `$` to the end of the word.
2. Generate every rotation of the marked word using string slicing.
3. Map each rotation back to the original word.
4. For a single-wildcard query `X*Y`, search rotations beginning with `Y$X` (GUI feature).

**Example CLI output**

```text
Enter your choice: 3
Enter a word: hello
hello$ -> hello
ello$h -> hello
llo$he -> hello
lo$hel -> hello
o$hell -> hello
$hello -> hello
```

**Example wildcard test in the GUI**

```text
Input word: hello
Wildcard query: he*o
Rotated query prefix: o$he
Match: YES
```

The rotated query prefix `o$he` matches the rotation `o$hell`.

| Wildcard query | Prefix | Matches `hello`? |
| --- | --- | --- |
| `he*o` | `o$he` | Yes |
| `*lo` | `lo$` | Yes |
| `hel*` | `$hel` | Yes |
| `he*z` | `z$he` | No |

**GUI:** Open **Permuterm index**, enter a word and an optional wildcard query, and click **Generate permuterm index**.

**Application:** Prefix, suffix and partial-word matching. This project demonstrates one word at a time, not a full vocabulary-wide permuterm dictionary.

### 4. Edit distance

Levenshtein edit distance is the minimum number of single-character operations needed to transform a source string into a target string. Each insertion, deletion or substitution costs one; identical characters cost zero.

The algorithm uses dynamic programming. For source prefix length `i` and target prefix length `j`, the recurrence is:

```text
D(i, 0) = i
D(0, j) = j
D(i, j) = min(
    D(i-1, j) + 1,          # deletion
    D(i, j-1) + 1,          # insertion
    D(i-1, j-1) + cost     # match or substitution
)
cost = 0 if the current characters match, otherwise 1
```

NLTK's `edit_distance()` calculates the distance. `edit_distance_align()` returns an alignment used by `transform_word()` to reconstruct the intermediate strings.

**Example CLI output**

```text
Enter your choice: 4
Enter source word: kitten
Enter target word: sitting
Minimum edit distance: 3
Transformation: kitten -> sitten -> sittin -> sitting
```

| Step | Current word | Operation |
| --- | --- | --- |
| 0 | `kitten` | Initial word |
| 1 | `sitten` | Substitute `k` with `s` |
| 2 | `sittin` | Substitute `e` with `i` |
| 3 | `sitting` | Insert `g` |

**More examples**

| Source | Target | Minimum distance | Transformation |
| --- | --- | ---: | --- |
| cat | cut | 1 | `cat -> cut` |
| book | books | 1 | `book -> books` |
| plane | plan | 1 | `plane -> plan` |
| flaw | lawn | 2 | `flaw -> law -> lawn` |

**GUI:** Open **Edit distance**, enter source and target words, and click **Calculate edit distance**. The distance, transformation path and individual operations are displayed.

**Application:** Spell checking, query correction and approximate string matching. This module compares two supplied strings; it does not automatically recommend corrected dictionary words.

## Libraries and functions

| Library / module | Function or resource | Purpose |
| --- | --- | --- |
| `nltk.tokenize` | `wordpunct_tokenize()` | Split text into word and punctuation tokens |
| `nltk.stem` | `PorterStemmer`, `stem()` | Reduce words to stems |
| `nltk.metrics.distance` | `edit_distance()` | Compute Levenshtein distance |
| `nltk.metrics.distance` | `edit_distance_align()` | Recover a minimum-cost alignment |
| `sklearn.feature_extraction.text` | `ENGLISH_STOP_WORDS` | English stop-word vocabulary |
| `re` | `findall()` | Extract Boolean query tokens |
| `collections` | `defaultdict(set)`, `deque()` | Build posting lists and process query tokens |
| `gradio` | `Blocks`, `Tabs`, `Textbox`, `Dataframe`, `File`, `Button` | Construct the interactive interface |
| `pypdf` | `PdfReader`, `extract_text()` | Read text from PDF pages |
| `docx` | `Document()` | Extract Word document paragraphs |
| `pathlib` | `Path`, `read_text()` | Handle local text files and paths |

**Core user-defined functions**

| Function | Purpose |
| --- | --- |
| `preprocess(text)` | Return normalized tokens |
| `inverted_index(documents)` | Build term-to-document posting sets |
| `boolean_query(query, index, documents)` | Parse and evaluate a Boolean expression |
| `parse(level=1)` | Internal recursive parser that enforces operator precedence |
| `permuterm_index(word)` | Generate cyclic rotations and map them to the original word |
| `transform_word(source, target)` | Return distance and transformation steps |
| `main()` | Run the interactive CLI menu |
| `build_app()` | Construct and connect the Gradio interface |

## Project structure

```text
information-retrieval-system/
├── app.py             # Gradio graphical interface and callbacks
├── irs.py             # Core algorithms and command-line interface
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

If the core file retains its original name `irs_assignment.py`, run `python irs_assignment.py` instead and use `from irs_assignment import ...` in `app.py`. If renamed to `irs.py`, the GUI import must be `from irs import ...`.

## Complexity and limitations

| Technique | Computational characteristics |
| --- | --- |
| Text preprocessing | Processes each token; actual cost depends on token lengths and stemming |
| Inverted index | Processes the collection once per index build; stores one posting per distinct term/document pair |
| Boolean retrieval | Depends on the query and sizes of the posting sets; the CLI reuses its index for multiple queries |
| Permuterm index | `n + 1` strings of length `n + 1`; O(n²) time and storage for materialized rotations |
| Edit distance | O(mn) time and O(mn) matrix space for nonempty strings of lengths m and n; transformation reconstruction also builds intermediate strings |

- The preprocessing pipeline uses English stop words and Porter stemming; it does not implement lemmatization or multilingual normalization.
- Boolean search supports individual alphabetic terms and explicit Boolean operators, not phrase queries, ranking or integrated wildcard expansion.
- The GUI currently rebuilds the inverted index on each search; the CLI reuses the index until the user leaves the Boolean module.
- The GUI permuterm test supports one `*` wildcard for the supplied word. The CLI prints rotations only.
- Edit distance is case-sensitive and uses unit-cost operations; character transposition is not enabled. Multiple optimal transformation paths may exist.
- Scanned PDFs need OCR before import. DOCX extraction reads paragraphs, not all embedded structures.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| `ModuleNotFoundError` for a dependency | Run `python -m pip install -r requirements.txt` using the same Python interpreter that runs the application. |
| `ModuleNotFoundError: No module named 'irs_assignment'` | If the core file is `irs.py`, change the GUI import to `from irs import ...`, preserving the imported names. |
| Browser does not open | Open the local URL shown in the terminal manually. |
| No documents match | Check the query syntax and confirm that the terms survive preprocessing. |
| PDF has no extractable text | Use a text-based PDF or perform OCR first. |

## Team and academic context

Developed as a three-member academic project for the **Information Retrieval Systems** subject (Assignment 1, Part B). The objective is to understand and demonstrate foundational retrieval techniques through interactive, reproducible examples.

| Member | Name | Roll number |
| --- | --- | --- |
| 1 | Add name | Add roll number |
| 2 | Add name | Add roll number |
| 3 | Add name | Add roll number |

## References

- [NLTK documentation](https://www.nltk.org/)
- [scikit-learn documentation](https://scikit-learn.org/)
- [Gradio documentation](https://www.gradio.app/docs)
- [Introduction to Information Retrieval — Stanford University](https://nlp.stanford.edu/IR-book/)
- [PyPDF documentation](https://pypdf.readthedocs.io/)
- [python-docx documentation](https://python-docx.readthedocs.io/)
