"""Base class and helpers for the llm_sql task (from the ADRS LLM-SQL benchmark).

Programs do `from solver import Algorithm`. Self-contained on purpose: the
original imported a trie from a module named `utils`, which is too generic a
name to put on sys.path.
"""
from typing import List

import pandas as pd


class Algorithm:
    def __init__(self, df: pd.DataFrame = None):
        self.df = df

    def reorder(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Subclasses should implement this!")

    @staticmethod
    def get_groups_values(df: pd.DataFrame):
        """Value counts over all cells."""
        if df.empty:
            return {}
        value_counts = df.stack().value_counts()
        if value_counts.empty:
            return {}
        return value_counts

    @staticmethod
    def calculate_length(value):
        if isinstance(value, bool):
            val = 4  # length of 'True' or 'False'
        elif isinstance(value, (int, float)):
            val = len(str(value))
        elif isinstance(value, str):
            val = len(value)
        else:
            val = 0
        return val**2

    @staticmethod
    def drop_col(df: pd.DataFrame, col):
        return df.drop(columns=[col])

    @staticmethod
    def drop_rows(df: pd.DataFrame, rows):
        return df.drop(index=rows)

    @staticmethod
    def merging_columns(
        df: pd.DataFrame, col_names: List[str], delimiter: str = "_", prepended: bool = False
    ) -> pd.DataFrame:
        """Replace the columns col_names by one column holding their values
        concatenated (no separator) in the given order."""
        if not all(col in df.columns for col in col_names):
            raise ValueError("Column names not found in DataFrame")
        if len(set(df[col_names].nunique())) != 1:
            raise ValueError(
                f"Columns to be merged {col_names}, do not have the same number of unique values"
            )
        merged_names = delimiter.join(col_names)
        if prepended:
            df[merged_names] = df[col_names].apply(
                lambda x: merged_names
                + ": "
                + delimiter.join([val.split(": ", 1)[1] for col, val in zip(col_names, x)]),
                axis=1,
            )
        else:
            df[merged_names] = df[col_names].apply(
                lambda x: "".join([f"{val}" for val in x]), axis=1
            )
        df = df.drop(columns=col_names)
        return df

    @staticmethod
    def calculate_col_stats(df: pd.DataFrame, enable_index=False):
        """[(col, num_groups, avg_len**2, score)] sorted by score, highest first;
        score = avg_len**2 * (rows per distinct value - 1)."""
        num_rows = len(df)
        column_stats = []
        for col in df.columns:
            if col == "original_index":
                continue
            num_groups = df[col].nunique()
            if df[col].dtype == "bool":
                avg_length = 4
            else:
                avg_length = df[col].astype(str).str.len().mean()
            avg_length = avg_length**2
            if num_groups == 0 or num_rows == num_groups:
                score = 0
            else:
                score = avg_length * (num_rows / num_groups - 1)
            column_stats.append((col, num_groups, avg_length, score))
        if enable_index and "original_index" in df.columns:
            column_stats.append(("original_index", len(df), 0, 0))
        column_stats.sort(key=lambda x: x[3], reverse=True)
        return num_rows, column_stats
