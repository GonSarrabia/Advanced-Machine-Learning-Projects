from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from Evaluation.plots import plot_2d_projection


def pca_representation(reps, labels, label_names, filename="pca_q2"):
    print("PCA representation")
    pca = PCA(n_components=2)
    reps_pca = pca.fit_transform(reps.numpy())
    plot_2d_projection(reps_pca, labels, label_names, title="PCA on Encoder Representations", filename=filename)


def t_sne_representation(reps, labels, label_names, filename="tsne_q2"):
    print("T-SNE representation")
    tsne = TSNE(n_components=2)
    reps_tsne = tsne.fit_transform(reps.numpy())
    plot_2d_projection(reps_tsne, labels, label_names, title="T-SNE on Encoder Representations", filename=filename)
