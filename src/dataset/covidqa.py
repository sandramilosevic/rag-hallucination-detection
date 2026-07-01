from datasets import load_from_disk
import pandas as pd
from .base import BaseDataset


class CovidQA(BaseDataset):
    def load(self) -> pd.DataFrame:
        dataset = load_from_disk('data/covidqa')['test']

        df = pd.DataFrame(dataset).drop_duplicates('question')

        rename_map = {'passage': 'c', 'question': 'q', 'answer': 'r'}
        df = df.rename(columns=rename_map)

        label = {'PASS': 1, 'FAIL': 0}
        df['label'] = df['label'].map(label)
        assert df['label'].notna().all()

        return df[self.REQUIRED_COLUMNS]
