
import argparse
from io import BytesIO
from pathlib import Path
import time

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--manifest",
    required=True,
)

parser.add_argument(
    "--task-id",
    type=int,
    required=True,
)

parser.add_argument(
    "--chunk-size",
    type=int,
    default=250,
)

parser.add_argument(
    "--status-dir",
    required=True,
)

args = parser.parse_args()


# ============================================================
# CONFIG
# ============================================================

manifest_path = Path(
    args.manifest
)

status_dir = Path(
    args.status_dir
)

status_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD THIS ARRAY TASK'S CHUNK
# ============================================================

df = pd.read_csv(
    manifest_path
)

start = (
    args.task_id
    * args.chunk_size
)

end = min(
    start + args.chunk_size,
    len(df)
)

chunk = (
    df.iloc[start:end]
    .copy()
    .reset_index(drop=True)
)

print("=" * 80)
print(
    f"Task {args.task_id}"
)
print(
    f"Rows {start:,} to {end - 1:,}"
)
print(
    f"Images in task: {len(chunk):,}"
)
print("=" * 80)


# ============================================================
# REQUEST SESSION WITH RETRIES
# ============================================================

retry_strategy = Retry(
    total=4,
    connect=4,
    read=4,
    status=4,
    backoff_factor=1.5,
    status_forcelist=[
        429,
        500,
        502,
        503,
        504,
    ],
    allowed_methods=[
        "GET",
    ],
    respect_retry_after_header=True,
)

adapter = HTTPAdapter(
    max_retries=retry_strategy
)

session = requests.Session()

session.mount(
    "http://",
    adapter
)

session.mount(
    "https://",
    adapter
)

session.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 "
            "(compatible; academic-research-image-downloader/1.0)"
        )
    }
)


# ============================================================
# EXISTING IMAGE CHECK
# ============================================================

def valid_existing_image(path):
    """
    Return True only if an existing image can actually
    be opened and verified by PIL.
    """

    if not path.exists():
        return False

    if path.stat().st_size == 0:
        return False

    try:

        with Image.open(path) as img:
            img.verify()

        return True

    except Exception:
        return False


# ============================================================
# DOWNLOAD ONE IMAGE
# ============================================================

def download_image(
    url,
    output_path,
):
    """
    Download image, decode with PIL, convert to RGB,
    and save as a standardized JPEG.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Skip an already valid local image
    # --------------------------------------------------------

    if valid_existing_image(
        output_path
    ):

        return (
            "existing",
            "",
            output_path.stat().st_size,
        )

    # Remove corrupt previous attempt if present
    if output_path.exists():

        try:
            output_path.unlink()
        except Exception:
            pass

    try:

        response = session.get(
            url,
            timeout=30,
        )

        response.raise_for_status()

        content = response.content

        if not content:

            return (
                "download_failed",
                "empty response",
                0,
            )

        # ----------------------------------------------------
        # Decode image
        # ----------------------------------------------------

        with Image.open(
            BytesIO(content)
        ) as img:

            img.load()

            # Handle transparency before JPEG conversion
            if img.mode not in (
                "RGB",
                "L",
            ):
                img = img.convert(
                    "RGB"
                )

            elif img.mode == "L":
                img = img.convert(
                    "RGB"
                )

            # Save atomically through temporary path
            tmp_path = (
                output_path.parent
                / (
                    output_path.stem
                    + ".tmp.jpg"
                )
            )

            img.save(
                tmp_path,
                format="JPEG",
                quality=95,
                optimize=True,
            )

        # ----------------------------------------------------
        # Verify saved file
        # ----------------------------------------------------

        with Image.open(
            tmp_path
        ) as check:

            check.verify()

        tmp_path.replace(
            output_path
        )

        return (
            "success",
            "",
            output_path.stat().st_size,
        )

    except UnidentifiedImageError as exc:

        return (
            "invalid_image",
            str(exc),
            0,
        )

    except requests.RequestException as exc:

        return (
            "download_failed",
            str(exc),
            0,
        )

    except Exception as exc:

        return (
            "processing_failed",
            str(exc),
            0,
        )


# ============================================================
# PROCESS CHUNK
# ============================================================

results = []

for idx, row in chunk.iterrows():

    asin = row["parent_asin"]

    url = row["image_url"]

    image_path = row["image_path"]

    status, error, file_size = (
        download_image(
            url,
            image_path,
        )
    )

    results.append(
        {
            "dataset": row["dataset"],
            "parent_asin": asin,
            "image_url": url,
            "image_path": image_path,
            "status": status,
            "error": error,
            "file_size_bytes": file_size,
        }
    )

    if (
        (idx + 1) % 25 == 0
        or
        (idx + 1) == len(chunk)
    ):

        print(
            f"Processed "
            f"{idx + 1:,}/"
            f"{len(chunk):,}"
        )


# ============================================================
# SAVE TASK STATUS
# ============================================================

result_df = pd.DataFrame(
    results
)

status_file = (
    status_dir
    / f"status_{args.task_id:04d}.csv"
)

result_df.to_csv(
    status_file,
    index=False,
)

print("\n" + "=" * 80)
print("TASK COMPLETE")
print("=" * 80)

print(
    result_df["status"]
    .value_counts(
        dropna=False
    )
)

print(
    f"\nStatus file:\n"
    f"{status_file}"
)
