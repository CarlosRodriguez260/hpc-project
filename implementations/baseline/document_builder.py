
import polars as plrs

def agg_descriptions(df: plrs.DataFrame, col_name: str, alias: str) -> plrs.DataFrame:
    """Groups a Synthea child table by PATIENT and joins unique descriptions."""
    return (
        df.filter(plrs.col(col_name).is_not_null())
        .group_by("PATIENT")
        .agg(plrs.col(col_name).unique().sort().str.join(", ").alias(alias))
    )

def documentBuilder(tables):
    # In the future, other aggregations can be made for different 
    # tables, but currently only a patients one will be used.

    # Aggregation with Description -> Patients:
    # Allergies
    # Conditions
    # Medications
    # Procedures

    allergies = agg_descriptions(tables["allergies"], "DESCRIPTION", "allergies")
    conditions = agg_descriptions(tables["conditions"], "DESCRIPTION", "conditions")
    medications = agg_descriptions(tables["medications"], "DESCRIPTION", "medications")
    procedures = agg_descriptions(tables["procedures"], "DESCRIPTION", "procedures")

    patient_df = (
        tables["patients"]
        .select(["Id","BIRTHDATE", "DEATHDATE", "SSN", "FIRST", "LAST", "GENDER", "CITY", "STATE"])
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
