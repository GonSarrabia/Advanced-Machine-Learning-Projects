import faiss

def compute_knn_density_scores(train_reps, test_reps, k= 2):
    train_np = train_reps.numpy().astype('float32')
    test_np = test_reps.numpy().astype('float32')

    index = faiss.IndexFlatL2(train_np.shape[1])
    index.add(train_np)

    distances, _ = index.search(test_np, k)
    inverse_density_scores = distances.mean(axis=1)

    return inverse_density_scores