"""Retrieve the published inputs and verify their bytes before analysis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from io import BytesIO
import py7zr
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from src.nhanes.merging import TABLE_NAMES

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data/input_sha256.json").read_text())
NH_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
BR_BASE = "https://www.cdc.gov/brfss/annual_data/2024/"
FPED = "FPED_DR1TOT_1720_sas.EXE"
SAS = "fped_dr1tot_1720.sas7bdat"
BOOK = "USCODE24_LLCP_082125.HTML"
URLS = {
    **{name + ".xpt": NH_BASE + name + ".xpt" for name in TABLE_NAMES},
    FPED: "https://www.ars.usda.gov/ARSUserFiles/80400530/apps/" + FPED,
    "BRFSS_2024_XPT.zip": BR_BASE + "files/LLCP2024XPT.zip",
    "BRFSS_2024_Codebook.zip": BR_BASE + "zip/codebook24_llcp-v2-508.zip",
    "AI4FoodDB.zip": "https://bidalab.eps.uam.es/static/AI4FoodDB/AI4FoodDB.zip",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, name):
    if digest(path) != MANIFEST[name]:
        raise ValueError(f"SHA-256 отличается от паспорта: {name}")


def verified_copy(path, name, write):
    """Publish a new copy only after verification. Preserve any prior data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            write(stream)
        verify(temporary, name)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def extract_zip(archive, name, target):
    if target.is_file():
        verify(target, name)
        return
    with ZipFile(archive) as bundle:
        member, = [m for m in bundle.namelist() if Path(m).name.strip() == name]
        with bundle.open(member) as source:
            verified_copy(target, name, lambda out: shutil.copyfileobj(source, out))


def prepare(raw=None, offline=False):
    raw = Path(raw or os.environ.get("HAB_DATA_DIR", ROOT / "data/raw")).resolve()
    cache = ROOT / ".hab-cache"
    cache.mkdir(exist_ok=True)
    paths = {}
    for name, url in URLS.items():
        primary = raw / "nhanes" / name if name.endswith((".xpt", ".EXE")) else raw / name
        path = next((p for p in (primary, raw / name) if p.is_file()), primary)
        if path.is_file():
            verify(path, name)
        elif offline:
            raise FileNotFoundError(f"Отсутствует {name}; источник {url}, каталог {path.parent}")
        else:
            try:
                with urlopen(url, timeout=90) as source:
                    verified_copy(path, name, lambda out: shutil.copyfileobj(source, out))
            except OSError as exc:
                raise OSError(f"Не удалось получить {name} из {url}. Поместите проверенную копию в {path}.") from exc
        paths[name] = path
    for name, archive in [(BOOK, "BRFSS_2024_Codebook.zip"), ("LLCP2024.XPT", "BRFSS_2024_XPT.zip")]:
        paths[name] = cache / name
        extract_zip(paths[archive], name, paths[name])
    paths[SAS] = cache / SAS
    if paths[SAS].exists():
        verify(paths[SAS], SAS)
    else:
        payload = paths[FPED].read_bytes()
        start = payload.index(bytes.fromhex("377abcaf271c"))
        def unpack(stream):
            with TemporaryDirectory(dir=cache) as folder, py7zr.SevenZipFile(BytesIO(payload[start:])) as archive:
                if archive.getnames() != [SAS]:
                    raise ValueError("Неожиданное содержимое USDA FPED")
                archive.extract(path=folder, targets=[SAS])
                with (Path(folder) / SAS).open("rb") as source:
                    shutil.copyfileobj(source, stream)
        verified_copy(paths[SAS], SAS, unpack)
    with ZipFile(paths["AI4FoodDB.zip"]) as bundle:
        for name, expected in MANIFEST.items():
            if "/" in name:
                with bundle.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"SHA-256 отличается: AI4FoodDB/{name}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.raw, args.offline)
    print(f"Проверены все {len(MANIFEST)} контрольных сумм.")
