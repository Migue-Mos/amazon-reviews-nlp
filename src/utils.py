from bs4 import BeautifulSoup
import spacy

def remove_html(text):
    return BeautifulSoup(text, "html.parser").get_text()

def tokenize_and_remove_stopwords_pipe(texts):
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    tokens_list = []
    for doc in nlp.pipe(
        texts,
        batch_size=1000,
        n_process=4
    ):
        tokens = [
            token.text
            for token in doc
            if not token.is_stop and token.is_alpha
        ]
        tokens_list.append(tokens)
    return tokens_list

def lemmatize_tokens_pipe(token_lists):
    texts = [" ".join(tokens) for tokens in token_lists]
    lemmas = []
    for doc in nlp.pipe(texts, batch_size=1000, n_process=4):
        lemmas.append([token.lemma_ for token in doc if token.is_alpha])
    return lemmas