"""Restore the original relative paths expected by production programs in a disposable directory."""
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from pathlib import Path
from shutil import copyfile
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "provenance" / "paths.json"


def pack_members(members, manifest=False):
    """Write a portable bundle. Fixed member timestamps make notebook input bundles reproducible."""
    output = BytesIO()
    entries = []
    with ZipFile(output, "w") as archive:
        def add(name, data):
            info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, data)

        for name, data in members:
            add(name, data)
            if manifest:
                entries.append(f"{sha256(data).hexdigest()}  {name}\n")
        if manifest:
            add("MANIFEST.sha256", "".join(entries).encode("utf-8"))
    return output.getvalue()


def read_record(relative_path):
    """Restore numerical production records and the associated documentation."""
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing {relative_path}. Restore this file from the repository.")
    if not relative_path.endswith((".zip.json", ".ipynb.json")):
        return path.read_bytes()
    record = json.loads(path.read_bytes())
    if record["type"] == "members":
        members = ((name, read_record(source)) for name, source in record["members"])
        return pack_members(members, record["manifest"])
    if record["type"] == "zip":
        result = bytearray()
        for header, member, level in record["members"]:
            result.extend(b64decode(header))
            data = read_record(member)
            if level:
                codec = zlib.compressobj(level, zlib.DEFLATED, -15)
                data = codec.compress(data) + codec.flush()
            result.extend(data)
        result.extend(b64decode(record["end"]))
        data = bytes(result)
    else:
        notebook = record["template"]
        for index, kind, member, width, prefix, suffix, as_lines in record["insertions"]:
            raw = read_record(member)
            if kind == "source":
                replacement = raw.decode()
            else:
                encoded = b64encode(raw).decode("ascii")
                replacement = prefix + "\n".join(textwrap.wrap(encoded, width)) + suffix
            cell = notebook["cells"][index]
            source = cell["source"].replace("@@STORED_CONTENT@@", replacement)
            cell["source"] = source.splitlines(keepends=True) if as_lines else source
        indent, ascii_only, ending = record["format"]
        data = (json.dumps(notebook, indent=indent, ensure_ascii=ascii_only) + ending).encode()
    if sha256(data).hexdigest() != record["checksum"]:
        raise ValueError(f"Could not restore the production input exactly: {relative_path}")
    return data


def stage(directory, names=None):
    """Copy inputs so production scripts may use their original paths without modifying the deposit."""
    paths = json.loads(INDEX.read_bytes())
    if names is None:
        velocities = json.loads((ROOT / "provenance/velocity-paths.json").read_bytes())
        paths.update(velocities)
    for name in paths if names is None else names:
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = paths[name]
        if source.endswith((".zip.json", ".ipynb.json")):
            dest.write_bytes(read_record(source))
        elif (ROOT / source).is_file():
            copyfile(ROOT / source, dest)
        else:
            raise FileNotFoundError(f"Missing {source}. Restore this file from the repository.")
