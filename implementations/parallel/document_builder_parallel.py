"""Stage 1b — parallel document building (patient-sliced, folded into stage 1).

The baseline `document_builder.py` joins four Synthea child tables into one
profile per patient and formats a `content` column. Here:

1. the rank that loaded a needed table computes the same per-patient
   aggregation the baseline computes and broadcasts it to every rank;
2. every rank builds the document rows for its *contiguous patient slice*
   only (the actual parallel chunking/document-construction step);
3. rank 0 gathers the slices; concatenating them in rank order reproduces
   the baseline `patients.csv` row order exactly (bit-identical gate).

The polars expressions below are copied verbatim from the baseline so the
resulting DataFrame is byte-for-byte identical per row.
"""

import polars as plrs
from mpi4py import MPI

DOC_TABLES = ["patients", "allergies", "conditions", "medications", "procedures"]


def agg_descriptions(df: plrs.DataFrame, col_name: str, alias: str) -> plrs.DataFrame:
    """Groups a Synthea child table by PATIENT and joins unique descriptions.

    Identical to `baseline/document_builder.py:agg_descriptions`.
    """
    return (
        df.filter(plrs.col(col_name).is_not_null())
        .group_by("PATIENT")
        .agg(plrs.col(col_name).unique().sort().str.join(", ").alias(alias))
    )


def build_documents(
    patients_df: plrs.DataFrame,
    aggs: dict[str, plrs.DataFrame],
    start: int = 0,
    end: int | None = None,
) -> plrs.DataFrame:
    """Baseline-equivalent document builder, optionally restricted to a row slice.

    `aggs` maps {"allergies", "conditions", "medications", "procedures"} to
    their aggregated frames. The patients frame is sliced *before* the joins
    so each rank only pays for its own share of the formatting work; the
    per-row result is identical to building the full frame and slicing after.
    """
    patients = patients_df if end is None else patients_df.slice(start, end - start)

    allergies = aggs["allergies"]
    conditions = aggs["conditions"]
    medications = aggs["medications"]
    procedures = aggs["procedures"]

    patient_df = (
        patients
        .select(["Id", "BIRTHDATE", "DEATHDATE", "SSN", "FIRST", "LAST",
                 "GENDER", "CITY", "STATE"])
        .join(allergies, left_on="Id", right_on="PATIENT", how="left")
        .join(conditions, left_on="Id", right_on="PATIENT", how="left")
        .join(medications, left_on="Id", right_on="PATIENT", how="left")
        .join(procedures, left_on="Id", right_on="PATIENT", how="left")
    )

    return patient_df.with_columns(
        plrs.format(
            "PatientFirstName: {}.\n"
            "PatientLastName: {}.\n"
            "PatientSSN: {}.\n"
            "PatientGender: {}.\n"
            "PatientCity: {}.\n"
            "PatientState: {}.\n"
            "PatientBirthDay: {}.\n"
            "PatientDeathDay: {}.\n"
            "AllergiesList: {}.\n"
            "ConditionsList: {}.\n"
            "MedicationsList: {}.\n"
            # "ObservationsList: {}.\n"
            "ProceduresList: {}.\n",
            plrs.col("FIRST"),
            plrs.col("LAST"),
            plrs.col("SSN"),
            plrs.col("GENDER").fill_null("None"),
            plrs.col("CITY"),
            plrs.col("STATE"),
            plrs.col("BIRTHDATE"),
            plrs.col("DEATHDATE").fill_null("None"),
            plrs.col("allergies").fill_null("None"),
            plrs.col("conditions").fill_null("None"),
            plrs.col("medications").fill_null("None"),
            # plrs.col("observations").fill_null("None"),
            plrs.col("procedures").fill_null("None"),
        ).alias("content")
    )


def _broadcast_table(comm: MPI.Comm, tables: dict, table_names: list[str],
                     name: str, agg_alias: str | None = None):
    """Broadcast a loaded table (or its per-patient aggregation) from its owner."""
    n_ranks = comm.Get_size()
    if name not in table_names:
        raise ValueError(f"required table {name!r} missing from CSV directory")

    owner = table_names.index(name) % n_ranks

    if comm.Get_rank() == owner:
        if agg_alias is None:
            payload = tables[name]
        else:
            payload = agg_descriptions(tables[name], "DESCRIPTION", agg_alias)
    else:
        payload = None

    return comm.bcast(payload, root=owner)


def distribute_build_inputs(comm: MPI.Comm, tables: dict, table_names: list[str]):
    """Every rank ends up with `patients_df` + the four aggregated child frames."""
    patients_df = _broadcast_table(comm, tables, table_names, "patients")
    aggs = {
        "allergies": _broadcast_table(comm, tables, table_names, "allergies", "allergies"),
        "conditions": _broadcast_table(comm, tables, table_names, "conditions", "conditions"),
        "medications": _broadcast_table(comm, tables, table_names, "medications", "medications"),
        "procedures": _broadcast_table(comm, tables, table_names, "procedures", "procedures"),
    }
    return patients_df, aggs


def gather_documents(comm: MPI.Comm, local_df: plrs.DataFrame,
                     n_patients: int) -> plrs.DataFrame | None:
    """Gather rank slices; rank 0 concatenates in rank order (original row order)."""
    rank_id = comm.Get_rank()
    rows = local_df.to_dicts()
    slices = comm.gather((rank_id, rows), root=0)

    if rank_id != 0:
        return None

    ordered_rows: list[dict] = []
    for _, rows_i in slices:  # gather returns slices in rank order
        ordered_rows.extend(rows_i)
    assert len(ordered_rows) == n_patients, (
        f"gathered {len(ordered_rows)} document rows, expected {n_patients}"
    )
    return plrs.DataFrame(ordered_rows)
