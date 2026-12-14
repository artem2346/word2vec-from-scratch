import re
import numpy as np

patern = r"\w[^.,!?;\t\n\r]*"


corpus = [
    "I love machine learning.",
    "I love deep learning.",
    "Machine learning is powerful.",
    "Deep learning is interesting.",
]


def tokenize(corpus):
    splited_strings = []
    for i in corpus:
        formatted_name = re.findall(patern, i.lower())
        splited_tokens = formatted_name[0].split()
        splited_strings.append(splited_tokens)

    return splited_strings


def build_vocabulary(tokens):
    word_to_idx = {}
    idx_to_word = {}
    count = 0

    for sentence in tokens:
        for word in sentence:
            if word not in word_to_idx:
                word_to_idx[word] = count
                idx_to_word[count] = word
                count += 1

    vocab_size = len(word_to_idx)

    return word_to_idx, idx_to_word, vocab_size


def generate_training_pairs(tokens, word_to_idx, window_size):
    list_of_pars = []
    for sentence in tokens:
        for index, word in enumerate(sentence):
            start = max(0, index - window_size)
            end = min(len(sentence), index + window_size + 1)
            for i in range(start, end):
                if i == index:
                    continue
                center = word_to_idx[word]
                context = word_to_idx[sentence[i]]
                list_of_pars.append((center, context))

    return list_of_pars


def one_hot(idx, vocab_size):
    vector = np.zeros(vocab_size)
    vector[idx] = 1
    return vector


def prepare_training_data(training_pairs, vocab_size):
    list_X = []
    list_Y = []

    for x, y in training_pairs:
        vector_X = one_hot(x, vocab_size)
        vector_Y = one_hot(y, vocab_size)
        list_X.append(vector_X)
        list_Y.append(vector_Y)

    matrix_X = np.array(list_X, dtype=np.float32)
    matrix_Y = np.array(list_Y, dtype=np.float32)

    return matrix_X, matrix_Y


def initialize_weights(vocab_size, embedding_dim):
    rng = np.random.default_rng(120)
    W1 = rng.uniform(-0.1, 0.1, size=(vocab_size, embedding_dim))
    W2 = rng.uniform(-0.1, 0.1, size=(embedding_dim, vocab_size))
    return W1, W2


def forward(X, W1, W2):

    H = np.matmul(X, W1)
    Z = np.matmul(H, W2)
    exponent_matrix = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    sum_elemets_in_matrix = np.sum(exponent_matrix, axis=1, keepdims=True)
    softmax = exponent_matrix / sum_elemets_in_matrix
    return H, softmax


def cross_entropy_loss(Y, Y_pred):
    size_of_dataset = np.shape(Y)[0]
    limitation = np.clip(Y_pred, 1e-10, 1.0 - 1e-10)
    formula_cross_entropy = (
        -1 / size_of_dataset * np.sum(np.sum(Y * np.log(limitation)))
    )
    return formula_cross_entropy


def backward(X, Y, Y_pred, H, W2):
    dZ = (Y_pred - Y) / len(Y)
    dw2 = np.matmul(H.transpose(), dZ)
    dH = np.matmul(dZ, W2.transpose())
    dw1 = np.matmul(X.transpose(), dH)
    return dw1, dw2


def update_weights(W1, W2, dW1, dW2, learning_rate):
    W1_new = W1 - learning_rate * dW1
    W2_new = W2 - learning_rate * dW2
    return W1_new, W2_new


def train(X, Y, W1, W2, learning_rate, epochs):
    loss_history = []
    probability_history = []
    for i in range(epochs):
        H, Y_pred = forward(X, W1, W2)
        loss = cross_entropy_loss(Y, Y_pred)
        dw1, dw2 = backward(X, Y, Y_pred, H, W2)
        W1_update, W2_update = update_weights(W1, W2, dw1, dw2, learning_rate)
        loss_history.append(loss)
        probability = np.exp(-loss)
        probability_history.append(probability)
        W1 = W1_update
        W2 = W2_update

    return W1, W2, loss_history, probability_history


def get_embedding(word, word_to_idx, W1):
    num = word_to_idx.get(word, None)
    if num is not None:
        return W1[num]
    return None


def cosine_similarity(A, B):
    scalar_dot = np.inner(A, B)
    A_len_vector = np.linalg.norm(A)
    B_len_vector = np.linalg.norm(B)
    if (
        np.all(A_len_vector == 0)
        or np.any(np.isnan(A_len_vector))
        or np.all(B_len_vector == 0)
        or np.any(np.isnan(B_len_vector))
    ):
        return None
    cos_similarity = scalar_dot / (A_len_vector * B_len_vector)
    return cos_similarity


def most_similar(word, word_to_idx, idx_to_word, W1, top_k=None):
    result = []
    word_embedding = get_embedding(word, word_to_idx, W1)
    if word_embedding is None:
        raise ValueError("dictionary doesn't have this word")
    for i in range(len(W1)):
        if i == word_to_idx[word]:
            continue
        similarity = cosine_similarity(W1[i], word_embedding)
        if similarity == None:
            raise ValueError("We recieve none")

        result.append((idx_to_word[i], similarity))
        sorted_list = sorted(result, key=lambda x: x[1], reverse=True)
    if top_k == None:
        top_k = len(result)
    return sorted_list[0:top_k]


splited_strings = tokenize(corpus)
word_to_idx, idx_to_word, vocab_size = build_vocabulary(splited_strings)
list_of_pair = generate_training_pairs(splited_strings, word_to_idx, 1)
X, Y = prepare_training_data(list_of_pair, len(word_to_idx))
W1, W2 = initialize_weights(len(word_to_idx), 3)
W1_new, W2_new, loss_data, probability = train(X, Y, W1, W2, 0.1, 1000)
similar_words = most_similar("machine", word_to_idx, idx_to_word, W1_new, 3)

print(similar_words)


##python3 main.py
