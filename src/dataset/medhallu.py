from .base import BaseDataset
from datasets import load_from_disk
import pandas as pd


class MedHallu(BaseDataset):
    def load(self):
        dataset = load_from_disk('data/medhallu')
        df = pd.DataFrame(dataset['train']).drop_duplicates('Question')

        df['Knowledge'] = df['Knowledge'].apply(lambda x: ' '.join(x))

        rename_map = {'Question': 'q', 'Knowledge': 'c'}

        df_answer = df.rename(
            columns={**rename_map, 'Ground Truth': 'r'}
        ).assign(label=1)

        df_hallu = df.rename(
            columns={**rename_map, 'Hallucinated Answer': 'r'}
        ).assign(label=0)

        return pd.concat(
            [df_answer, df_hallu], ignore_index=True
        )[self.REQUIRED_COLUMNS]
