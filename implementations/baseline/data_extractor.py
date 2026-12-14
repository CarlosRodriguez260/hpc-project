import csv
import polars as plrs
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parents[2] / "synthea" / "output" / "csv"
def dataExtractor(PRINT_DFS: bool):
    tables = {}
    table_names = []
    # count = 0
    for item in CSV_PATH.glob("*.csv"):
        # print(item.stem)
        table_names.append(item.stem)
        tables[item.stem] = plrs.read_csv(
            item,
            schema_overrides={
                "OUTSTANDING1": plrs.Float64,
                "OUTSTANDINGP": plrs.Float64,
                "OUTSTANDING2": plrs.Float64
                }
        )
        # count += 1
        # print(count)

    for df_name in tables:
        with plrs.Config(
            tbl_rows=-1,          # Show all rows
            tbl_cols=-1,          # Show all columns
            fmt_str_lengths=100,  # Prevent long text from cutting off with '...'
            tbl_width_chars=1000  # Prevent horizontal wrapping
        ):
           if(PRINT_DFS):
            Path("/tables_df").mkdir(parent=True, exist_ok=True)
            print(df_name)
            with open("tables_df/dataframe_view" + f"{df_name}.txt", "w", encoding="utf-8") as f:
                    f.write(str(tables[df_name]))

    print(f"Synthea Extraction Done ({len(tables)} tables loaded!)")
    return (tables, table_names)