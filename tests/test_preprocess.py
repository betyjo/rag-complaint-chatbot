"""Unit tests for src/preprocess.py — Task 1."""

import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import clean_narrative, filter_products, preprocess

_BASE = {
    "Complaint ID": 1,
    "Product": "Credit card",
    "Issue": "Billing dispute",
    "Sub-issue": None,
    "Consumer complaint narrative": "The bank charged me twice for the same purchase.",
    "Company": "Bank A",
    "State": "CA",
    "Date received": "2023-01-15",
}


class TestCleanNarrative:
    def test_lowercase(self):
        assert clean_narrative("UPPER CASE TEXT") == "upper case text"

    def test_removes_boilerplate(self):
        result = clean_narrative("I am writing to file a complaint about my card.")
        assert "i am writing to file a complaint" not in result

    def test_removes_special_chars(self):
        result = clean_narrative("charge@$100 #unexpected!")
        assert "@" not in result
        assert "$" not in result
        assert "#" not in result

    def test_collapses_whitespace(self):
        result = clean_narrative("too   many    spaces")
        assert "  " not in result

    def test_empty_returns_empty(self):
        assert clean_narrative("") == ""
        assert clean_narrative(None) == ""

    def test_preserves_content(self):
        result = clean_narrative("bank charged unexpected fee of 50 dollars")
        assert "bank" in result
        assert "fee" in result


class TestFilterProducts:
    def test_keeps_credit_card(self):
        df = pd.DataFrame([_BASE])
        assert len(filter_products(df)) == 1

    def test_normalises_variant(self):
        df = pd.DataFrame([{**_BASE, "Product": "Credit Card or Prepaid Card"}])
        out = filter_products(df)
        assert out.iloc[0]["product_category"] == "credit card"

    def test_drops_mortgage(self):
        df = pd.DataFrame([{**_BASE, "Product": "Mortgage"}])
        assert len(filter_products(df)) == 0

    def test_drops_empty_narrative(self):
        df = pd.DataFrame([
            {**_BASE, "Consumer complaint narrative": None},
            {**_BASE, "Consumer complaint narrative": "   "},
        ])
        assert len(filter_products(df)) == 0

    def test_keeps_money_transfer(self):
        df = pd.DataFrame([{**_BASE, "Product": "Money transfers"}])
        out = filter_products(df)
        assert out.iloc[0]["product_category"] == "money transfer"


class TestPreprocess:
    def test_output_has_required_columns(self):
        df = pd.DataFrame([_BASE])
        out = preprocess(df)
        for col in ["complaint_id", "product_category", "clean_narrative"]:
            assert col in out.columns

    def test_drops_very_short_narrative(self):
        df = pd.DataFrame([{**_BASE, "Consumer complaint narrative": "bad"}])
        assert len(preprocess(df)) == 0

    def test_valid_row_survives(self):
        df = pd.DataFrame([_BASE])
        assert len(preprocess(df)) == 1
