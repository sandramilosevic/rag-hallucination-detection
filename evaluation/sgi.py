import numpy as np
from sentence_transformers import SentenceTransformer


class SGI:
    def __init__(self, model_name: str, config: dict):
        self.model = SentenceTransformer(model_name)
        self.model.max_length = 512
        self.epsilon = config["sgi"]["epsilon"]

    def compute(self, q: str, c: str, r: str) -> float:
        q_emb, c_emb, r_emb = self.model.encode(
            [q, c, r], normalize_embeddings=True
        )
        theta_rq = np.arccos(np.clip(r_emb @ q_emb, -1, 1))
        theta_rc = np.arccos(np.clip(r_emb @ c_emb, -1, 1))
        return float(theta_rq / (theta_rc + self.epsilon))

    def compute_batch(self, q_emb, c_emb, r_emb):
        theta_rq = np.arccos(np.clip((r_emb * q_emb).sum(axis=1), -1, 1))
        theta_rc = np.arccos(np.clip((r_emb * c_emb).sum(axis=1), -1, 1))
        return theta_rq / (theta_rc + self.epsilon)
