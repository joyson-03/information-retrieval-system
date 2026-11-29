import re
from collections import defaultdict, deque
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
from nltk.metrics.distance import edit_distance, edit_distance_align
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()

# Five built-in documents chosen so that every technique has something to show:
#   inflections (computing/computers, searched/searching, stored/storage) -> stemming, wildcard and edit-distance demos
#   stop words, capitals, punctuation and numbers ("24") -> preprocessing
#   overlapping vocabulary -> AND / OR / NOT give different answers in Boolean retrieval and the incidence matrix
SAMPLE_DOCUMENTS = {
    'D1': 'The students are studying cloud computing, and the computers are running 24 hours a day.',
    'D2': 'Cloud computing provides scalable storage for large data!',
    'D3': 'Machine learning uses data. The learned models improve search results.',
    'D4': 'Search engines retrieve documents. Searching and retrieving documents needs an index of terms.',
    'D5': 'Students stored data in cloud storage and searched the stored documents.',
}
SAMPLE_WORD_PAIRS = [('kitten', 'sitting'), ('search', 'searched'), ('computers', 'computing'),
                     ('storage', 'stored'), ('learned', 'learning')]


def sample_vocabulary(documents=None):
    """Sorted unique words (lowercase, no stop words) of the documents - handy for the permuterm index."""
    documents = documents or SAMPLE_DOCUMENTS
    return sorted({w for text in documents.values() for w in wordpunct_tokenize(text.lower())
                   if w.isalpha() and w not in ENGLISH_STOP_WORDS})

# Built-in example texts for the preprocessing demo: (title, text)
PREPROCESS_SAMPLES = [
    ('Students and computers', 'The students are studying, and the computers are running.'),
    ('Search engines', 'Search engines index millions of web pages and rank the results by relevance.'),
    ('Research papers', "Dr. Smith published 3 papers on machine learning in 2024!"),
    ('Pets and gardens', 'Cats and dogs were playing happily, while the boy was running quickly through the gardens.'),
    ('Boolean operators', 'Boolean queries combine terms using AND, OR and NOT operators.'),
]


def preprocess(text):
    tokens = wordpunct_tokenize(text.lower())
    return [stemmer.stem(t) for t in tokens
            if t.isalpha() and t not in ENGLISH_STOP_WORDS]


def inverted_index(documents):
    index = defaultdict(set)
    for doc_id, text in documents.items():
        for term in preprocess(text):
            index[term].add(doc_id)
    return index


def boolean_query(query, index, documents):
    tokens = deque(re.findall(r'\w+|[^\w\s]', query.upper()))
    universe = set(documents)
    precedence = {'OR': 1, 'AND': 2}

    def parse(level=1):
        if not tokens:
            raise ValueError('Missing query term')
        token = tokens.popleft()
        if token == 'NOT':
            result = universe - parse(3)
        elif token == '(':
            result = parse()
            if not tokens or tokens.popleft() != ')':
                raise ValueError('Missing closing parenthesis')
        elif token.isalpha() and token not in precedence:
            terms = preprocess(token)
            result = index.get(terms[0], set()) if terms else set()
        else:
            raise ValueError('Invalid query term: ' + token)
        while tokens and precedence.get(tokens[0], 0) >= level:
            op = tokens.popleft()
            right = parse(precedence[op] + 1)
            result = result & right if op == 'AND' else result | right
        return result

    result = parse()
    if tokens:
        raise ValueError('Unexpected query token: ' + tokens[0])
    return sorted(result)


# ---------------------------------------------------------------------------
# Incidence matrix: rows = terms, columns = documents, cell = 1 if the term
# occurs in the document. A query is answered by combining whole rows with
# bitwise AND / OR / NOT (first document = most significant bit).
# ---------------------------------------------------------------------------
def incidence_matrix(index, doc_ids):
    """Build {term: [0/1 per document]} from an inverted index."""
    return {term: [int(d in index[term]) for d in doc_ids] for term in sorted(index)}


def bits_to_mask(bits):
    mask = 0
    for bit in bits:
        mask = (mask << 1) | bit
    return mask


def mask_to_bits(mask, n):
    return format(mask, f'0{n}b') if n else ''


def mask_to_docs(mask, doc_ids):
    n = len(doc_ids)
    return [d for i, d in enumerate(doc_ids) if (mask >> (n - 1 - i)) & 1]


def term_labels(documents):
    """{index term: first original word seen}, so the matrix can show 'storage' instead of 'storag'."""
    labels = {}
    for text in documents.values():
        for word in wordpunct_tokenize(text.lower()):
            if word.isalpha() and word not in ENGLISH_STOP_WORDS:
                labels.setdefault(stemmer.stem(word), word)
    return labels


class IncidenceQuery:
    """Evaluates a Boolean query on the incidence matrix (NOT > AND > OR, brackets allowed).

    Follows the same rules as boolean_query(): stop words match nothing and
    invalid tokens raise ValueError. After evaluate():
      steps              [number, expression, bit vector, matching documents] per operation
      term_vectors       {query word: bit vector} for every term in the query
      vector_expression  textbook form, e.g. '110100 AND 110111 AND 101111 = 100100'
                         (a NOT in front of a term is shown as the complemented vector)
    """

    OPERATORS = {'AND', 'OR', 'NOT'}

    def __init__(self, matrix, doc_ids, normalize=preprocess):
        self.doc_ids = list(doc_ids)
        self.n = len(self.doc_ids)
        self.full = (1 << self.n) - 1
        self.rows = {term: bits_to_mask(bits) for term, bits in matrix.items()}
        self.normalize = normalize
        self.steps = []
        self.term_vectors = {}
        self.vector_expression = ''
        self.tokens = []
        self.pos = 0

    def evaluate(self, query):
        self.tokens = re.findall(r'\w+|[^\w\s]', query)
        self.pos = 0
        self.steps = []
        self.term_vectors = {}
        mask, _, vector, _ = self._or()
        if self.pos < len(self.tokens):
            raise ValueError('Unexpected query token: ' + self.tokens[self.pos])
        self.vector_expression = f'{vector} = {mask_to_bits(mask, self.n)}'
        return mask

    def _peek(self):
        return self.tokens[self.pos].upper() if self.pos < len(self.tokens) else None

    def _record(self, expression, mask):
        docs = ', '.join(mask_to_docs(mask, self.doc_ids)) or 'none'
        self.steps.append([len(self.steps) + 1, expression, mask_to_bits(mask, self.n), docs])

    # Each parse method returns (mask, expression text, vector text, is_single_vector).
    def _or(self):
        left, text, vector, single = self._and()
        while self._peek() == 'OR':
            self.pos += 1
            right, rtext, rvector, _ = self._and()
            left, text, vector = left | right, f'{text} OR {rtext}', f'{vector} OR {rvector}'
            single = False
            self._record(text, left)
        return left, text, vector, single

    def _and(self):
        left, text, vector, single = self._not()
        while self._peek() == 'AND':
            self.pos += 1
            right, rtext, rvector, _ = self._not()
            left, text, vector = left & right, f'{text} AND {rtext}', f'{vector} AND {rvector}'
            single = False
            self._record(text, left)
        return left, text, vector, single

    def _not(self):
        if self._peek() == 'NOT':
            self.pos += 1
            mask, text, vector, single = self._not()
            mask, text = ~mask & self.full, f'NOT {text}'
            vector = mask_to_bits(mask, self.n) if single else f'NOT {vector}'  # complement the vector itself
            self._record(text, mask)
            return mask, text, vector, single
        return self._atom()

    def _atom(self):
        if self.pos >= len(self.tokens):
            raise ValueError('Missing query term')
        token = self.tokens[self.pos]
        self.pos += 1
        if token == '(':
            mask, text, vector, _ = self._or()
            if self._peek() != ')':
                raise ValueError('Missing closing parenthesis')
            self.pos += 1
            return mask, f'({text})', f'({vector})', False
        if not token.isalpha() or token.upper() in self.OPERATORS:
            raise ValueError('Invalid query term: ' + token)
        terms = self.normalize(token)
        if not terms:  # stop word: matches nothing, like boolean_query()
            mask, label = 0, f'{token} [stop word]'
        else:
            mask = self.rows.get(terms[0], 0)  # unseen term: in no document
            label = token
        bits = mask_to_bits(mask, self.n)
        self.term_vectors.setdefault(token, bits)
        self._record(label, mask)
        return mask, token, bits, True


def permuterm_index(word):
    marked = word + '$'
    return {marked[i:] + marked[:i]: word for i in range(len(marked))}


def permuterm_vocabulary(words):
    """One permuterm index for several words. A rotation identifies its word uniquely, so nothing collides."""
    index = {}
    for word in words:
        index.update(permuterm_index(word))
    return index


def permuterm_prefix(pattern):
    """Rotate a wildcard query so the * ends up last: he*o -> o$he, *lo -> lo$, hel* -> $hel, h*l*o -> o$h."""
    parts = pattern.lower().split('*')
    if len(parts) == 1:  # no wildcard: exact match
        return parts[0] + '$'
    return parts[-1] + '$' + parts[0]


def permuterm_lookup_text(pattern):
    """One plain-English line saying what the rotated lookup does."""
    prefix = permuterm_prefix(pattern)
    if '*' not in pattern:
        return f'No * in the query, so only the exact word matches. Looking for the rotation: {prefix}'
    return f'Looking for rotations that start with: {prefix}'


def permuterm_search(pattern, index):
    """Words in a permuterm index that match a pattern with one or more * wildcards.

    Looks up the rotations that start with the rotated query, then checks the
    middle parts (X*Y*Z needs Y as well, as in the textbook).
    """
    pattern = pattern.strip().lower()
    if not pattern or not all(c.isalpha() or c == '*' for c in pattern):
        raise ValueError('Use letters and * only, e.g. he*o, *lo, hel*, h*l*o')
    prefix = permuterm_prefix(pattern)
    full = re.compile('.*'.join(re.escape(p) for p in pattern.split('*')))
    return sorted({word for rotation, word in index.items()
                   if rotation.startswith(prefix) and full.fullmatch(word)})


def transform_word(source, target):
    steps = [source]
    alignment = edit_distance_align(source, target)
    current = source
    for (i, j), (ni, nj) in zip(alignment, alignment[1:]):
        if ni == i:  # Insertion
            current = current[:j] + target[j] + current[j:]
        elif nj == j:  # Deletion
            current = current[:j] + current[j+1:]
        elif source[i] != target[j]:  # Substitution
            current = current[:j] + target[j] + current[j+1:]
        else:
            continue
        steps.append(current)
    return edit_distance(source, target), steps


def print_sample_documents():
    for doc_id, text in SAMPLE_DOCUMENTS.items():
        print(f'{doc_id}: {text}')


def read_documents():
    """Ask for documents. Press Enter to use the built-in samples. Returns {doc_id: text} or None."""
    answer = input("Enter number of documents (or press Enter to use the 5 sample documents): ").strip()
    if not answer:
        print_sample_documents()
        return dict(SAMPLE_DOCUMENTS)
    try:
        n = int(answer)
        if n <= 0:
            raise ValueError
    except ValueError:
        print("Enter a positive integer.")
        return None
    return {f'D{i}': input(f'Enter document D{i}: ') for i in range(1, n + 1)}


def show_edit_distance(source, target):
    distance, steps = transform_word(source, target)
    print(f"\n{source or '∅'} -> {target or '∅'}")
    print("Minimum edit distance:", distance)
    print("Transformation:", ' -> '.join(step or '∅' for step in steps))


def print_matrix(matrix, doc_ids, labels=None):
    """Print the term-document incidence matrix in textbook layout (terms down, documents across)."""
    labels = labels or {}
    if not matrix:
        print("No indexable terms (every word was a stop word or not alphabetic).")
        return
    names = {term: labels.get(term, term) for term in matrix}
    width = max(4, *(len(name) for name in names.values()))
    col = max(2, *(len(d) for d in doc_ids))
    print(f"{'':<{width}}  " + '  '.join(f'{d:>{col}}' for d in doc_ids))
    for term in sorted(matrix, key=names.get):
        print(f'{names[term]:<{width}}  ' + '  '.join(f'{b:>{col}}' for b in matrix[term]))


def main():
    while True:
        print("\n===== INFORMATION RETRIEVAL SYSTEM =====")
        print("1. Text preprocessing")
        print("2. Boolean retrieval")
        print("3. Incidence matrix")
        print("4. Permuterm index")
        print("5. Edit distance")
        print("6. Exit")
        choice = input("Enter your choice: ").strip()

        if choice == '1':
            print("\nSample documents:")
            for number, (_, sample) in enumerate(PREPROCESS_SAMPLES, 1):
                print(f'{number}. {sample}')
            answer = input(f"Enter 1-{len(PREPROCESS_SAMPLES)} for a sample, 'all' for every sample, "
                           "or type your own text: ").strip()
            if answer.lower() == 'all':
                texts = [sample for _, sample in PREPROCESS_SAMPLES]
            elif answer.isdigit() and 1 <= int(answer) <= len(PREPROCESS_SAMPLES):
                texts = [PREPROCESS_SAMPLES[int(answer) - 1][1]]
            elif answer:
                texts = [answer]
            else:
                print("Nothing entered.")
                continue
            for text in texts:
                print("\nText:", text)
                print("Normalized tokens:", preprocess(text))

        elif choice == '2':
            documents = read_documents()
            if documents is None:
                continue
            index = inverted_index(documents)
            print("\nInverted index:")
            for term, ids in sorted(index.items()):
                print(f'{term}: {sorted(ids)}')

            print("\nUse AND, OR, NOT and parentheses.")
            print("Press Enter without a query to return to the menu.")
            while True:
                query = input("Enter Boolean query: ").strip()
                if not query:
                    break
                try:
                    hits = boolean_query(query, index, documents)
                    print("Retrieved documents:", hits)
                    for doc_id in hits:
                        print(f'{doc_id}: {documents[doc_id]}')
                except ValueError as exc:
                    print("Invalid query:", exc)

        elif choice == '3':
            documents = read_documents()
            if documents is None:
                continue
            doc_ids = list(documents)
            index = inverted_index(documents)
            matrix = incidence_matrix(index, doc_ids)
            print("\nTerm-document incidence matrix:")
            print_matrix(matrix, doc_ids, term_labels(documents))
            print("Matrix element (t, d) is 1 if document d contains term t, and 0 otherwise.")

            print("\nUse AND, OR, NOT and parentheses.")
            print("Press Enter without a query to return to the menu.")
            while True:
                query = input("Enter Boolean query: ").strip()
                if not query:
                    break
                evaluator = IncidenceQuery(matrix, doc_ids)
                try:
                    mask = evaluator.evaluate(query)
                except ValueError as exc:
                    print("Invalid query:", exc)
                    continue
                print("\nQuery:", query)
                if evaluator.term_vectors:
                    print("Term vectors:", ', '.join(f'{t} = {v}' for t, v in evaluator.term_vectors.items()))
                print("Complement the NOT terms, then combine the vectors bit by bit:")
                print(evaluator.vector_expression)
                matched = mask_to_docs(mask, doc_ids)
                print("Retrieved documents:", matched)
                for doc_id in matched:
                    print(f'{doc_id}: {documents[doc_id]}')
                same = set(matched) == set(boolean_query(query, index, documents))
                print("Matches inverted-index result:", "YES" if same else "NO")

        elif choice == '4':
            words = input("Enter a word, or several words separated by spaces "
                          "(or press Enter to use the words of the sample documents): ").lower().split()
            words = words or sample_vocabulary()
            if not all(w.isalpha() for w in words):
                print("Enter alphabetic words only.")
                continue
            index = permuterm_vocabulary(words)
            indexed = sorted(set(index.values()))
            if len(index) <= 30:
                for rotation, original in index.items():
                    print(f'{rotation} -> {original}')
            else:
                print(f'{len(indexed)} words -> {len(index)} rotations (too many to list; try wildcard queries below)')

            print("\nWords in the index:", indexed)
            print("Wildcard search: * stands for any characters, e.g. he*o, *lo, hel*, h*l*o.")
            print("Without a *, only the exact word matches. Only the words above can be found.")
            print("Press Enter without a query to return to the menu.")
            while True:
                pattern = input("Enter wildcard query: ").strip()
                if not pattern:
                    break
                try:
                    matches = permuterm_search(pattern, index)
                except ValueError as exc:
                    print("Invalid query:", exc)
                    continue
                print(permuterm_lookup_text(pattern))
                if matches:
                    print("Matching words:", matches)
                else:
                    print("Matching words: none (the index only contains:", ', '.join(indexed) + ")")

        elif choice == '5':
            source = input("Enter source word (or press Enter to try the sample word pairs): ")
            if not source:
                for pair in SAMPLE_WORD_PAIRS:
                    show_edit_distance(*pair)
                continue
            target = input("Enter target word: ")
            show_edit_distance(source, target)

        elif choice == '6':
            print("Exiting IRS.")
            break

        else:
            print("Invalid choice. Enter a number from 1 to 6.")


if __name__ == '__main__':
    main()
