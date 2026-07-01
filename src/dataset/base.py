from abc import ABC, abstractmethod
import pandas as pd


class BaseDataset(ABC):
    REQUIRED_COLUMNS = ['q', 'c', 'r', 'label']

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Return dataframe with columns: q, c, r, label"""
        pass
