import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nltk.stem import SnowballStemmer
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             adjusted_rand_score, adjusted_mutual_info_score)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SEED = 42
stemmer = SnowballStemmer('english')


def clean(text):
    # Удаляем заголовки сообщений, цитаты, знаки и стоп-слова.
    text = re.split(r'\r?\n\s*\r?\n', text, maxsplit=1)[-1]
    text = '\n'.join(s for s in text.splitlines() if not s.lstrip().startswith('>'))
    return [stemmer.stem(w) for w in re.findall(r'[a-z]+', text.lower())
            if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def main():
    OUT.mkdir(exist_ok=True)
    # 1. Загружаем корпус. Метки сохраняем отдельно только для проверки.
    df = pd.read_csv(ROOT / 'corpus.csv').drop_duplicates('text').dropna().copy()
    df['tokens'] = df.text.map(clean)
    df = df[df.tokens.map(bool)].reset_index(drop=True)
    truth = df.pop('label')
    print(f'Документов после очистки: {len(df)}')
    # 2. Представляем документы двумя способами.
    tf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
    sparse = tf.fit_transform(df.tokens.map(' '.join))
    w2v = Word2Vec(df.tokens.tolist(), vector_size=50, window=5,
                   min_count=2, workers=1, seed=SEED, epochs=40, sg=1)
    def embed(tokens):
        vectors = [w2v.wv[w] for w in tokens if w in w2v.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(50)
    # Нормируем векторы, чтобы длина не определяла расстояние.
    features = {'TF-IDF': sparse.toarray(),
                'Word2Vec': normalize(np.stack(df.tokens.map(embed)))}
    words = tf.get_feature_names_out()
    rows, details = [], []
    for name, X in features.items():
        # 3. K-Means сам назначает номера кластеров; метки ему не передаются.
        model = KMeans(n_clusters=2, n_init=20, random_state=SEED)
        labels = model.fit_predict(X)
        # 4. Внутренние метрики используют только векторы и кластеры.
        # Внешние сравнивают результат с исходными тематиками.
        row = dict(method=name, silhouette=silhouette_score(X, labels),
                   CH=calinski_harabasz_score(X, labels),
                   ARI=adjusted_rand_score(truth, labels),
                   AMI=adjusted_mutual_info_score(truth, labels))
        rows.append(row)
        print(f'\n========== {name} ==========')
        for k, v in row.items():
            if k != 'method': print(f'{k}: {v:.4f}')
        # 5. Ключевые слова: средние веса TF-IDF внутри каждого кластера.
        # Выбросы: 5% наиболее удалённых от центра документов в кластере.
        dist = np.linalg.norm(X - model.cluster_centers_[labels], axis=1)
        outliers = np.zeros(len(df), dtype=bool)
        for c in range(2):
            ids = np.flatnonzero(labels == c)
            weights = np.asarray(sparse[ids].mean(axis=0)).ravel()
            top = words[np.argsort(weights)[-10:][::-1]].tolist()
            far = ids[np.argsort(dist[ids])[-int(np.ceil(len(ids)*.05)):]]
            outliers[far] = True
            print(f'Кластер {c}: {len(ids)} документов; слова: {", ".join(top)}')
            print(f'  Потенциальных выбросов: {len(far)}')
            for i in far:
                details.append(dict(method=name, cluster=c, index=i,
                                    distance=dist[i], original_label=truth.iloc[i],
                                    text=df.text.iloc[i]))
        cross = pd.crosstab(labels, truth)
        print('Сопоставление с исходными темами:\n', cross)
        cross.to_csv(OUT / f'{name}_clusters.csv')
        # 6. PCA только для рисунка, не для обучения K-Means.
        xy = PCA(n_components=2, random_state=SEED).fit_transform(X)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for c in range(2):
            ax.scatter(*xy[labels == c].T, s=22, alpha=.7, label=f'Кластер {c}')
        ax.scatter(*xy[outliers].T, facecolors='none', edgecolors='black',
                   s=85, label='Потенциальный выброс')
        ax.set(xlabel='Компонента 1', ylabel='Компонента 2', title=name)
        ax.legend(); fig.tight_layout(); fig.savefig(OUT / f'{name}.png', dpi=160); plt.close(fig)
    # 7. Сохраняем результаты для отчёта.
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(details).to_csv(OUT / 'outliers.csv', index=False)
    metrics.set_index('method')[['silhouette','ARI','AMI']].plot.bar(rot=0)
    plt.ylabel('Значение метрики'); plt.tight_layout()
    plt.savefig(OUT / 'comparison.png', dpi=160); plt.close()
    print('\nЛучший метод по ARI:', metrics.loc[metrics.ARI.idxmax(), 'method'])
    print('Результаты сохранены в results.')


if __name__ == '__main__':
    main()
