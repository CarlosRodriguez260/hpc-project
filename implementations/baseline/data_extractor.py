import csv
import polars as plrs
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parents[2] / "synthea" / "output" / "csv"
def dataExtractor():
    print("Hello!")