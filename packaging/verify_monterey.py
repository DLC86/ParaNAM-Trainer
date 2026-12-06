"""Check the real Intel Mach-O deployment versions, not just wheel tags or Info.plist."""
import os
from pathlib import Path
import plistlib
import struct
import sys

X86_64 = 0x01000007
LIMIT = 12 << 16
THIN = {b"\xcf\xfa\xed\xfe": "<", b"\xfe\xed\xfa\xcf": ">"}
FAT = {b"\xca\xfe\xba\xbe": (">", False), b"\xbe\xba\xfe\xca": ("<", False),
       b"\xca\xfe\xba\xbf": (">", True), b"\xbf\xba\xfe\xca": ("<", True)}

def slice_version(stream, offset):
    stream.seek(offset)
    magic = stream.read(4)
    if magic not in THIN:
        return None
    endian = THIN[magic]
    cpu, _, filetype, count, size, _, _ = struct.unpack(endian + "7I", stream.read(28))
    if cpu != X86_64:
        return None
    # MH_OBJECT is not a loadable executable/dylib.
    if filetype == 1:
        return ()
    commands = stream.read(size)
    cursor = 0
    versions = []
    for _ in range(count):
        command, length = struct.unpack_from(endian + "II", commands, cursor)
        if length < 8 or cursor + length > len(commands):
            raise ValueError("Malformed Mach-O load command")
        if command == 0x32:  # LC_BUILD_VERSION
            target, minimum = struct.unpack_from(endian + "II", commands, cursor + 8)
            if target != 1:
                raise ValueError("Non-macOS Intel executable in bundle")
            versions.append(minimum)
        elif command == 0x24:  # LC_VERSION_MIN_MACOSX
            versions.append(struct.unpack_from(endian + "I", commands, cursor + 8)[0])
        cursor += length
    if not versions:
        raise ValueError("Missing macOS deployment target")
    return tuple(versions)

def inspect(path):
    with path.open("rb") as stream:
        magic = stream.read(4)
        if magic in THIN:
            result = slice_version(stream, 0)
            if result is None:
                raise ValueError("No Intel slice")
            return result
        if magic not in FAT:
            return None
        endian, wide = FAT[magic]
        count = struct.unpack(endian + "I", stream.read(4))[0]
        # Java class files have the same magic; a valid fat header has few slices.
        if not 1 <= count <= 32:
            return None
        fmt = endian + ("IIQQII" if wide else "IIIII")
        entries = [struct.unpack(fmt, stream.read(struct.calcsize(fmt))) for _ in range(count)]
        results = [slice_version(stream, entry[2]) for entry in entries if entry[0] == X86_64]
        if not results or any(result is None for result in results):
            raise ValueError("No valid Intel slice")
        return tuple(v for result in results for v in result)

def version(number):
    return f"{number >> 16}.{(number >> 8) & 255}.{number & 255}"

def main():
    app = Path(sys.argv[1])
    with (app / "Contents" / "Info.plist").open("rb") as stream:
        assert plistlib.load(stream)["LSMinimumSystemVersion"] == "12.0"
    problems = []
    highest = 0
    checked = 0
    for root, dirs, files in os.walk(app, followlinks=False):
        for name in files:
            path = Path(root) / name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                versions = inspect(path)
                if versions is None or not versions:
                    continue
                checked += 1
                highest = max(highest, *versions)
                if max(versions) > LIMIT:
                    problems.append(f"{path.relative_to(app)} requires macOS {version(max(versions))}")
            except (OSError, ValueError, struct.error) as error:
                problems.append(f"{path.relative_to(app)}: {error}")
    print(f"Checked {checked} Intel Mach-O binaries; maximum deployment target {version(highest)}")
    for problem in problems:
        print(problem)
    if not checked or problems:
        raise SystemExit("Monterey compatibility check failed")

if __name__ == "__main__":
    main()
