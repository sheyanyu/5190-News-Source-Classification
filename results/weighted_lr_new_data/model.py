"""Project B. All fitted parameters are in the accompanying state dict."""
import json
import zlib

import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize





def style_features(texts):
    rows = []
    function_words = set("a an the of in on to for and by with as at is are was were that it from be has have had but its or this".split())
    connectors = set("after amid over before his her who how why about out into during against behind off".split())
    for title in texts:
        w = title.split()
        sizes = [len(t) for t in w]
        n = max(len(w), 1)
        L = len(title)
        f = sum(t in function_words for t in w)
        g = sum(t in connectors for t in w)
        single = sum(len(t) == 1 for t in w)
        core = [L, len(w), sum(sizes)/n, max(sizes,default=0), len(set(w))/n,
                sum(s<=3 for s in sizes)/n, sum(s>=8 for s in sizes)/n]
        shape = [L==70, L>70, L>=75, L<40, L<55, L>100, min(L,70)/70,
                 f>0, f>=2, f>=3, min(f,5)/3, g>0, g>=2, single>0, single>=2,
                 's' in w, 'u' in w, 't' in w, 'are' in w, 'was' in w,
                 (sizes[-1] if sizes else 0)<=2, (sizes[0] if sizes else 0)<=2,
                 sum(t.endswith('s') for t in w)/n, sum(t.endswith('ing') for t in w)/n,
                 'fox' in w, 'nbc' in w, 'trumps' in w, 'trump' in w]
        long_style = [L>70 and b for b in (f>0,f>=2,f>=3,single>0,'s' in w,g>0)]
        rows.append(core+shape+long_style)
    return np.asarray(rows,dtype=float)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("terms", torch.zeros(1647860, dtype=torch.uint8))
        self.register_buffer("idf", torch.zeros(463394, dtype=torch.float64))
        self.register_buffer("coef", torch.zeros(463435, dtype=torch.float64))
        self.register_buffer("bias", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(7, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(7, dtype=torch.float64))
        self._vectors = None


    def _init_vectors(self):
        if self._vectors is None:
            if not self.terms[0].item():
                raise RuntimeError("Load the matching model.pt before inference.")
            word, char = json.loads(zlib.decompress(self.terms.numpy().tobytes()))
            self._vectors = (
                CountVectorizer(vocabulary=word, ngram_range=(1, 2), dtype=np.float64),
                CountVectorizer(vocabulary=char, analyzer="char", ngram_range=(3, 5),
                                dtype=np.float64)
            )

    def _linear(self, texts, style):
        # Coefficients include the training margin scale and the selected cutoff.
        self._init_vectors()
        coef = self.coef.numpy()
        idf = self.idf.numpy()
        scores = np.full(len(texts), self.bias.item())
        start = 0
        for vector in self._vectors:
            counts = vector.transform(texts)
            end = start + counts.shape[1]
            counts.data *= idf[start:end][counts.indices]
            tfidf = normalize(counts, copy=False)
            scores += tfidf @ coef[start:end]
            start = end
        return scores + (0.5 * style) @ coef[start:]

    @torch.no_grad()
    def predict(self, batch):
        texts = list(batch)
        if not texts:
            return []
        style = style_features(texts)
        style[:, :7] = (style[:, :7] - self.mean.numpy()) / self.scale.numpy()
        scores = self._linear(texts, style)

        return np.where(scores > 0, "NBC", "FoxNews").tolist()
