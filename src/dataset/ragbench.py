from .base import BaseDataset
from datasets import load_from_disk
import pandas as pd


class RagBench(BaseDataset):
    def load(self):
        dataset = load_from_disk('data/ragbench')

        df = pd.DataFrame(dataset['train']).drop_duplicates('question')

        df['documents'] = df['documents'].apply(lambda x: ' '.join(x))

        rename_map = {'question': 'q', 'documents': 'c', 'response': 'r'}

        df = df.rename(columns=rename_map)
        df['label'] = (df['adherence_score'] >= 0.5).astype(int)

        return df[self.REQUIRED_COLUMNS]
