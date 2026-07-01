from .base import BaseDataset
from datasets import load_from_disk
import pandas as pd


class HaluEval(BaseDataset):
    def load(self):
        dataset = load_from_disk('data/halueval')['data']
        df = pd.DataFrame(dataset).drop_duplicates('question')

        rename_map = {'knowledge': 'c', 'question': 'q'}

        df_answer = df.rename(
            columns={**rename_map, 'right_answer': 'r'}
        ).assign(label=1)

        df_hallu = df.rename(
            columns={**rename_map, 'hallucinated_answer': 'r'}
        ).assign(label=0)

        df_answer = df_answer.sample(2500, random_state=42)
        df_hallu = df_hallu.sample(2500, random_state=42)

        return pd.concat(
            [df_answer, df_hallu], ignore_index=True
        )[self.REQUIRED_COLUMNS]
