import re
from collections import defaultdict, deque
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
from nltk.metrics.distance import edit_distance, edit_distance_align
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()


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


def permuterm_index(word):
    marked = word + '$'
    return {marked[i:] + marked[:i]: word for i in range(len(marked))}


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


def main():
    while True:
        print("\n===== INFORMATION RETRIEVAL SYSTEM =====")
        print("1. Text preprocessing")
        print("2. Boolean retrieval")
        print("3. Permuterm index")
        print("4. Edit distance")
        print("5. Exit")
        choice = input("Enter your choice: ").strip()

        if choice == '1':
            text = input("Enter text: ")
            print("Normalized tokens:", preprocess(text))

        elif choice == '2':
            try:
                n = int(input("Enter number of documents: "))
                if n <= 0:
                    raise ValueError
            except ValueError:
                print("Enter a positive integer.")
                continue

            documents = {f'D{i}': input(f'Enter document D{i}: ')
                         for i in range(1, n + 1)}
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
            word = input("Enter a word: ").strip()
            if not word.isalpha():
                print("Enter a single alphabetic word.")
                continue
            for rotation, original in permuterm_index(word).items():
                print(f'{rotation} -> {original}')

        elif choice == '4':
            source = input("Enter source word: ")
            target = input("Enter target word: ")
            distance, steps = transform_word(source, target)
            print("Minimum edit distance:", distance)
            print("Transformation:", ' -> '.join(s or '∅' for s in steps))

        elif choice == '5':
            print("Exiting IRS.")
            break

        else:
            print("Invalid choice. Enter a number from 1 to 5.")


if __name__ == '__main__':
    main()
