from fastapi import APIRouter
from fastapi import UploadFile, File, HTTPException
from typing import Annotated
from datetime import datetime
from pathlib import Path
import pandas as pd
import io
from services.cleaning import clean_visits

router = APIRouter(
    prefix="/upload",
    tags=["upload"],
)

# Build folder paths from the project root so the app works from any cwd
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Folder to upload the file
UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Separate folder for cleaned outputs so raw uploads are never overwritten
PROCESSED_DIR = PROJECT_ROOT / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

#Columns to be in the dataset
REQUIRED_COLUMNS = {
    "visit_date",
    "area_code",
    "diagnosis_text",
    "diagnosis_code",
    "age",
    "sex",
    "system",
    "temperature_c",
    "rash",
    "bleeding",
    "cough",
    "diarrhoea_or_vomiting"
}


@router.post("/csv")
async def upload_csv(
    opd_file: Annotated[UploadFile, File(...)],
    ayush_file: Annotated[UploadFile, File(...)]
):

    files = {
        "opd": opd_file,
        "ayush": ayush_file
    }

    validated_files = {}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # =================================
    # PASS 1: READ AND VALIDATE BOTH FILES
    # =================================

    for file_type, uploaded_file in files.items():

        # Check extension
        if not uploaded_file.filename or not uploaded_file.filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail=f"{file_type} file must be a CSV"
            )

        # Read original bytes
        contents = await uploaded_file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail=f"{file_type} file is empty"
            )

        # Read using Pandas
        try:
            df = pd.read_csv(io.BytesIO(contents))
        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"{file_type} file is not a valid CSV"
            )

        # Normalize column names
        df.columns = df.columns.str.strip()

        # Check whether data exists
        if df.empty:
            raise HTTPException(
                status_code=400,
                detail=f"{file_type} CSV contains no data"
            )

        # Check required columns
        missing_columns = REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail={
                    "file": file_type,
                    "missing_columns": sorted(missing_columns)
                }
            )

        # Check whether the correct file is uploaded
        systems = (
            df["system"]
            .dropna()
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        systems = set(systems[systems != ""])

        if file_type == "opd":

            if systems != {"allopathic"}:
                raise HTTPException(
                    status_code=400,
                    detail="OPD file must contain only Allopathic records"
                )

        elif file_type == "ayush":

            if "allopathic" in systems:
                raise HTTPException(
                    status_code=400,
                    detail="AYUSH file must not contain Allopathic records"
                )

        # Calculate date range
        dates = pd.to_datetime(
            df["visit_date"],
            errors="coerce"
        )

        valid_dates = dates.dropna()

        if valid_dates.empty:
            date_range = {
                "start": None,
                "end": None
            }
        else:
            date_range = {
                "start": str(valid_dates.min().date()),
                "end": str(valid_dates.max().date())
            }

        # Prepare filename
        saved_filename = f"{file_type}_{timestamp}.csv"

        # Keep everything in memory
        validated_files[file_type] = {
            "contents": contents,
            "df": df,
            "saved_filename": saved_filename,
            "rows": len(df),
            "date_range": date_range,
            "bad_dates": int(dates.isna().sum())
        }

    # =================================
    # PASS 2: SAVE BOTH FILES
    # =================================

    saved_paths = []

    try:
        # Ensure the upload folder exists before writing raw bytes
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        for file_type, data in validated_files.items():

            saved_path = UPLOAD_DIR / data["saved_filename"]

            # Save original uploaded bytes
            saved_path.write_bytes(data["contents"])

            saved_paths.append(saved_path)

    except OSError:

        # Remove partially saved files if saving fails
        for path in saved_paths:
            path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not save the uploaded files"
        )

    # =================================
    # PASS 3: CLEAN AND SAVE PROCESSED FILES
    # =================================

    processed_paths = []

    try:
        # Ensure the output folder exists before writing cleaned CSVs
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

        for file_type, data in validated_files.items():

            # Run cleaning only after both raw files are safely validated and stored
            cleaned_df, report = clean_visits(data["df"])

            processed_filename = f"clean_{file_type}_{timestamp}.csv"
            processed_path = PROCESSED_DIR / processed_filename

            # Save cleaned data without the DataFrame index column
            cleaned_df.to_csv(processed_path, index=False)
            processed_paths.append(processed_path)

            data["processed_filename"] = processed_filename
            data["cleaning_report"] = report

    except OSError:

        # Remove partially written processed files while leaving raw uploads intact
        for path in processed_paths:
            path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Could not save the processed files"
        )

    # =================================
    # RETURN SUMMARY
    # =================================

    summary = {}

    for file_type, data in validated_files.items():

        summary[file_type] = {
            "rows": data["rows"],
            "date_range": data["date_range"],
            "bad_dates": data["bad_dates"],
            "saved_filename": data["saved_filename"],
            "processed_filename": data["processed_filename"],
            "cleaning_report": data["cleaning_report"],
        }

    return {
        "message": "Both files uploaded and validated successfully",
        "summary": summary
    }