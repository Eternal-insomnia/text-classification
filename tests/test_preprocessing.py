"""Tests for data_processing.preprocessing module."""

from pathlib import Path

import pandas as pd
import pytest

from text_classification.data_processing.process import (
    clean_text,
    lemmatize_text,
    preprocess_dataframe,
    preprocess_pipeline,
    remove_stopwords,
)
from text_classification.data_processing.split import split_dataset


class TestCleanText:
    """Tests for the clean_text function."""

    def test_lowercase_conversion(self) -> None:
        """Test that text is converted to lowercase."""
        result = clean_text("Hello WORLD")
        assert result == "hello world"

    def test_html_removal(self) -> None:
        """Test that HTML tags are removed."""
        result = clean_text("<p>Hello <b>world</b></p>")
        assert "<" not in result
        assert ">" not in result
        assert "hello world" in result

    def test_url_removal(self) -> None:
        """Test that URLs are removed."""
        result = clean_text("Check https://example.com for more")
        assert "example.com" not in result
        assert "https" not in result
        assert "check for more" in result

    def test_special_characters_removal(self) -> None:
        """Test that special characters are removed."""
        result = clean_text("Hello, world! @#$%^&*()")
        assert "," not in result
        assert "!" not in result
        assert "@" not in result
        assert "hello world" in result

    def test_extra_whitespace_removal(self) -> None:
        """Test that extra whitespace is collapsed."""
        result = clean_text("Hello    world    test")
        assert "   " not in result
        assert result == "hello world test"

    def test_mixed_content(self) -> None:
        """Test cleaning text with mixed HTML, URLs, and special chars."""
        result = clean_text('<div class="test">Check <a href="http://test.com">this</a>!!!</div>')
        assert "<" not in result
        assert "http" not in result
        assert "!" not in result
        assert "check this" in result


class TestRemoveStopwords:
    """Tests for the remove_stopwords function."""

    def test_stopwords_removed(self) -> None:
        """Test that English stopwords are removed."""
        result = remove_stopwords("the quick brown fox")
        assert "the" not in result.split()
        assert "quick" in result.split()
        assert "brown" in result.split()
        assert "fox" in result.split()

    def test_no_stopwords(self) -> None:
        """Test text without stopwords remains unchanged."""
        result = remove_stopwords("quick brown fox")
        assert result == "quick brown fox"

    def test_empty_input(self) -> None:
        """Test empty string input."""
        result = remove_stopwords("")
        assert result == ""


class TestLemmatizeText:
    """Tests for the lemmatize_text function."""

    def test_basic_lemmatization(self) -> None:
        """Test that words are lemmatized."""
        result = lemmatize_text("running dogs")
        # 'running' should be lemmatized to 'run' or similar
        # 'dogs' should be lemmatized to 'dog'
        assert "run" in result or "running" in result
        assert "dog" in result

    def test_empty_input(self) -> None:
        """Test empty string input."""
        result = lemmatize_text("")
        assert result == ""

    def test_single_word(self) -> None:
        """Test single word lemmatization."""
        result = lemmatize_text("better")
        # 'better' should be lemmatized to 'good' or similar
        assert isinstance(result, str)


class TestPreprocessPipeline:
    """Tests for the full preprocessing pipeline."""

    def test_pipeline_integration(self) -> None:
        """Test the full pipeline on complex input."""
        result = preprocess_pipeline("<p>Check https://example.com for more information!!!</p>")
        assert "<" not in result
        assert "http" not in result
        assert "!" not in result
        assert isinstance(result, str)

    def test_pipeline_lowercase(self) -> None:
        """Test that pipeline lowercases text."""
        result = preprocess_pipeline("HELLO WORLD")
        assert result == result.lower()


class TestPreprocessDataFrame:
    """Tests for the preprocess_dataframe function."""

    def test_preprocess_dataframe_basic(self) -> None:
        """Test preprocessing a DataFrame column."""
        df = pd.DataFrame(
            {
                "text": ["Hello World!", "Test @#$"],
                "label": [0, 1],
            }
        )
        result = preprocess_dataframe(df, text_col="text")

        assert len(result) == 2
        assert "text" in result.columns
        assert "label" in result.columns
        assert "!" not in result["text"].iloc[0]

    def test_preprocess_dataframe_preserves_labels(self) -> None:
        """Test that labels are preserved after preprocessing."""
        df = pd.DataFrame(
            {
                "text": ["Hello", "World"],
                "label": [1, 2],
            }
        )
        result = preprocess_dataframe(df, text_col="text")

        pd.testing.assert_series_equal(result["label"], df["label"], check_names=False)

    def test_preprocess_dataframe_original_unchanged(self) -> None:
        """Test that original DataFrame is not modified."""
        df = pd.DataFrame(
            {
                "text": ["Hello World!"],
                "label": [0],
            }
        )
        original_text = df["text"].iloc[0]
        _ = preprocess_dataframe(df, text_col="text")

        assert df["text"].iloc[0] == original_text


"""Tests for data_processing.split module."""


@pytest.fixture()
def sample_df(tmp_path: Path) -> pd.DataFrame:
    """Create a sample DataFrame for testing."""
    return pd.DataFrame(
        {
            "text": [f"Sample text {i}" for i in range(100)],
            "label": [i % 3 for i in range(100)],
        }
    )


class TestTrainTestSplit:
    """Tests for the train_test_split function."""

    def test_split_sizes(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Test that train and test sets have correct sizes."""
        test_size = 0.2
        train_df, test_df = split_dataset(
            sample_df,
            test_size=test_size,
            random_state=42,
            datadir=tmp_path,
        )

        expected_train_size = int(len(sample_df) * (1 - test_size))
        expected_test_size = int(len(sample_df) * test_size)

        assert len(train_df) == expected_train_size
        assert len(test_df) == expected_test_size

    def test_stratification(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Test that class proportions are preserved in train and test sets."""
        train_df, test_df = split_dataset(
            sample_df,
            test_size=0.2,
            random_state=42,
            datadir=tmp_path,
        )

        original_proportions = sample_df["label"].value_counts(normalize=True).sort_index()
        train_proportions = train_df["label"].value_counts(normalize=True).sort_index()
        test_proportions = test_df["label"].value_counts(normalize=True).sort_index()

        assert all(abs(original_proportions - train_proportions) < 0.05), (
            "Train proportions should match original"
        )
        assert all(abs(original_proportions - test_proportions) < 0.05), (
            "Test proportions should match original"
        )

    def test_random_state_fixation(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Test that random_state produces deterministic results."""
        train_df_1, test_df_1 = split_dataset(
            sample_df,
            test_size=0.2,
            random_state=42,
            datadir=tmp_path / "split1",
        )
        train_df_2, test_df_2 = split_dataset(
            sample_df,
            test_size=0.2,
            random_state=42,
            datadir=tmp_path / "split2",
        )

        pd.testing.assert_frame_equal(
            train_df_1.reset_index(drop=True),
            train_df_2.reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            test_df_1.reset_index(drop=True),
            test_df_2.reset_index(drop=True),
        )

    def test_files_saved_to_disk(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Test that train and test PARQUET files are saved."""
        train_df, test_df = split_dataset(
            sample_df,
            test_size=0.2,
            random_state=42,
            datadir=tmp_path,
        )

        train_path = tmp_path / "train.parquet"
        test_path = tmp_path / "test.parquet"

        assert train_path.exists()
        assert test_path.exists()

        # Verify files can be read back
        train_loaded = pd.read_parquet(train_path)
        test_loaded = pd.read_parquet(test_path)

        assert len(train_loaded) == len(train_df)
        assert len(test_loaded) == len(test_df)

    def test_columns_preserved(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Test that all columns are preserved after splitting."""
        train_df, test_df = split_dataset(
            sample_df,
            test_size=0.2,
            random_state=42,
            datadir=tmp_path,
        )

        assert list(train_df.columns) == list(sample_df.columns)
        assert list(test_df.columns) == list(sample_df.columns)
        assert "text" in train_df.columns
        assert "label" in train_df.columns

    def test_custom_test_size(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Test split with custom test_size."""
        train_df, test_df = split_dataset(
            sample_df,
            test_size=0.3,
            random_state=42,
            datadir=tmp_path,
        )

        expected_test_size = int(len(sample_df) * 0.3)
        assert len(test_df) == expected_test_size
        assert len(train_df) == len(sample_df) - expected_test_size
