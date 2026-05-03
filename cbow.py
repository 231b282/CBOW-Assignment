import numpy as np
from utils import softmax

# -----------------------------
# Load corpus
# -----------------------------
with open("data.txt") as f:
    corpus = f.read().split()

# -----------------------------
# Vocabulary
# -----------------------------
vocab = list(set(corpus))
word_to_ix = {w: i for i, w in enumerate(vocab)}
ix_to_word = {i: w for w, i in word_to_ix.items()}
V = len(vocab)

# -----------------------------
# Hyperparameters
# -----------------------------
window_size = 2
embedding_dim = 10
learning_rate = 0.01
epochs = 100

# -----------------------------
# Initialize weights
# -----------------------------
W1 = np.random.randn(V, embedding_dim)
W2 = np.random.randn(embedding_dim, V)

# -----------------------------
# One-hot encoding
# -----------------------------
def one_hot(idx):
    vec = np.zeros(V)
    vec[idx] = 1
    return vec

# -----------------------------
# Generate training data
# -----------------------------
def generate_data(corpus, window_size):
    data = []
    for i in range(window_size, len(corpus) - window_size):
        context = []
        for j in range(-window_size, window_size + 1):
            if j != 0:
                context.append(word_to_ix[corpus[i + j]])
        target = word_to_ix[corpus[i]]
        data.append((context, target))
    return data

training_data = generate_data(corpus, window_size)

# -----------------------------
# Forward pass
# -----------------------------
def forward(context):
    # Average context embeddings
    h = np.zeros(embedding_dim)
    for idx in context:
        h += W1[idx]
    h = h / len(context)

    # Output layer
    u = np.dot(h, W2)

    # Softmax
    y_pred = softmax(u)

    return y_pred, h

# -----------------------------
# Loss function
# -----------------------------
def compute_loss(pred, target):
    return -np.log(pred[target] + 1e-9)

# -----------------------------
# Backward pass
# -----------------------------
def backward(context, target, y_pred, h):
    global W1, W2

    # One-hot target
    target_vec = np.zeros(V)
    target_vec[target] = 1

    # Error
    e = y_pred - target_vec

    # Gradients
    dW2 = np.outer(h, e)
    dW1 = np.dot(W2, e)

    # Update W1
    for idx in context:
        W1[idx] -= learning_rate * dW1 / len(context)

    # Update W2
    W2 -= learning_rate * dW2

# -----------------------------
# Training loop
# -----------------------------
for epoch in range(epochs):
    total_loss = 0

    for context, target in training_data:
        y_pred, h = forward(context)
        loss = compute_loss(y_pred, target)
        total_loss += loss

        backward(context, target, y_pred, h)

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# -----------------------------
# Similar words (cosine similarity)
# -----------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_embedding(word):
    return W1[word_to_ix[word]]

def most_similar(word):
    target_vec = get_embedding(word)
    sims = {}

    for w in vocab:
        sim = cosine_similarity(target_vec, get_embedding(w))
        sims[w] = sim

    sorted_words = sorted(sims.items(), key=lambda x: x[1], reverse=True)
    return sorted_words[1:6]

# -----------------------------
# Test similarity
# -----------------------------
print("\nSimilar words to 'learning':")
print(most_similar("learning"))