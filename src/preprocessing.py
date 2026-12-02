import string
from functools import lru_cache

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


NEGATION_WORDS = {"no", "not", "nor", "never"}


@lru_cache(maxsize=1)
def load_preprocessing_resources():

    stop_words = set(stopwords.words("english"))
    stop_words -= NEGATION_WORDS

    lemmatizer = WordNetLemmatizer()

    # Verify WordNet availability
    lemmatizer.lemmatize("symptoms")

    return stop_words, lemmatizer


def preprocess_text(text: str) -> str:

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = text.lower()

    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = text.split()

    stop_words, lemmatizer = load_preprocessing_resources()

    tokens = [word for word in tokens if word not in stop_words]

    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)
