"""Surprise SVD++ exposed as a Cornac explicit-rating recommender."""
import numpy as np
from cornac.models import Recommender

class SVDpp(Recommender):
    """Fit SVD++ using training-rating histories only, with cached user factors."""

    def __init__(self, name='SVD++', k=20, max_iter=20, learning_rate=0.007, lambda_reg=0.02, seed=123, cache_ratings=True, verbose=False):
        super().__init__(name=name, trainable=True, verbose=verbose)
        if k < 1 or max_iter < 1 or learning_rate <= 0 or (lambda_reg < 0):
            raise ValueError('Invalid SVD++ training configuration')
        self.k = k
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.lambda_reg = lambda_reg
        self.seed = seed
        self.cache_ratings = cache_ratings

    def fit(self, train_set, val_set=None):
        import pandas as pd
        from surprise import Dataset, Reader, SVDpp as SurpriseSVDpp
        super().fit(train_set, val_set)
        (users, items, ratings) = train_set.uir_tuple
        frame = pd.DataFrame(dict(user=users, item=items, rating=ratings))
        reader = Reader(rating_scale=(self.min_rating, self.max_rating))
        data = Dataset.load_from_df(frame, reader).build_full_trainset()
        self.estimator = SurpriseSVDpp(n_factors=self.k, n_epochs=self.max_iter, lr_all=self.learning_rate, reg_all=self.lambda_reg, random_state=self.seed, cache_ratings=self.cache_ratings, verbose=self.verbose).fit(data)
        self.user_factors = np.zeros((self.num_users, self.k))
        self.item_factors = np.zeros((self.num_items, self.k))
        self.user_bias = np.zeros(self.num_users)
        self.item_bias = np.zeros(self.num_items)
        self.known_users = np.zeros(self.num_users, dtype=bool)
        self.known_items = np.zeros(self.num_items, dtype=bool)
        for inner_user in data.all_users():
            user = int(data.to_raw_uid(inner_user))
            history = [item for (item, rating) in data.ur[inner_user]]
            implicit = self.estimator.yj[history].sum(axis=0) / np.sqrt(len(history))
            self.user_factors[user] = self.estimator.pu[inner_user] + implicit
            self.user_bias[user] = self.estimator.bu[inner_user]
            self.known_users[user] = True
        for inner_item in data.all_items():
            item = int(data.to_raw_iid(inner_item))
            self.item_factors[item] = self.estimator.qi[inner_item]
            self.item_bias[item] = self.estimator.bi[inner_item]
            self.known_items[item] = True
        return self

    def score(self, user_idx, item_idx=None):
        known_user = 0 <= user_idx < self.num_users and self.known_users[user_idx]
        baseline = self.global_mean + (self.user_bias[user_idx] if known_user else 0.0)
        if item_idx is None:
            scores = baseline + self.item_bias.copy()
            if known_user:
                scores += self.item_factors @ self.user_factors[user_idx]
            return scores
        known_item = 0 <= item_idx < self.num_items and self.known_items[item_idx]
        if known_item:
            baseline += self.item_bias[item_idx]
            if known_user:
                baseline += self.item_factors[item_idx] @ self.user_factors[user_idx]
        return float(baseline)
