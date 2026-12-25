#!/bin/bash
# Pack starlign with the official ONNX Runtime CPU library beside it. Makes
# starlign-<target>.zip, and starlign-<target>-webgpu.zip as well when a WebGPU
# wheel tag is given.
# Usage: pack-release.sh <rust-target> <ort-archive-name> <tgz|zip> <ort-version> [webgpu-wheel-tag]
set -euo pipefail

target="${1:?target}"
archive="${2:?archive}"
ext="${3:?ext}"
version="${4:?ort version}"
wheel_tag="${5:-}"
webgpu_version="0.6.0"

py() {
  if command -v python3 >/dev/null 2>&1; then
    python3 "$@"
  else
    python "$@"
  fi
}

url="https://github.com/microsoft/onnxruntime/releases/download/v${version}/${archive}.${ext}"
curl -fL --retry 3 -o ort.pkg "$url"
rm -rf ort-src
mkdir ort-src
if [ "$ext" = "zip" ]; then
  # Git's tar on Windows does not unpack zip files.
  py - ort.pkg ort-src << 'PY'
import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])
PY
else
  tar -xf ort.pkg -C ort-src
fi

libdir=""
while IFS= read -r dir; do
  libdir="$dir"
  break
done < <(find ort-src -type d -name lib)
if [ -z "$libdir" ]; then
  echo "ONNX Runtime archive has no lib directory" >&2
  find ort-src | head
  exit 1
fi

stage="starlign-${target}"
rm -rf "$stage"
mkdir -p "$stage/lib"
found=0
for file in "$libdir"/*; do
  base="$(basename "$file")"
  case "$base" in
    # Versioned names are links to the same file. Copying each would triple the size.
    *.so.* | *.[0-9]*.dylib) ;;
    *.so | *.dll | *.dylib)
      cp -L "$file" "$stage/lib/$base"
      found=1
      ;;
  esac
done
if [ "$found" -ne 1 ]; then
  echo "ONNX Runtime archive has no shared library" >&2
  find "$libdir" -maxdepth 1 | head
  exit 1
fi

bindir="starlign/target/${target}/release"
if [ -f "${bindir}/starlign.exe" ]; then
  cp -a "${bindir}/starlign.exe" "$stage/starlign.exe"
elif [ -f "${bindir}/starlign" ]; then
  cp -a "${bindir}/starlign" "$stage/starlign"
  chmod +x "$stage/starlign"
else
  echo "built binary not found in ${bindir}" >&2
  exit 1
fi

zip_stage() {
  rm -f "$1.zip"
  py - "$1" << 'PY'
import os, sys, zipfile
stage = sys.argv[1]
out = stage + ".zip"
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for dirpath, _, names in os.walk(stage):
        for name in sorted(names):
            full = os.path.join(dirpath, name)
            arc = os.path.relpath(full, ".").replace("\\", "/")
            zf.write(full, arc)
PY
  test -s "$1.zip"
}

# The lean zip: the tool and ONNX Runtime, for the CPU, and CUDA if you add it.
zip_stage "$stage"

if [ -n "$wheel_tag" ]; then
  # The WebGPU zip adds Microsoft's plugin. It ships only as a Python wheel, so its
  # library files are taken from that and put beside ONNX Runtime.
  web="${stage}-webgpu"
  rm -rf "$web"
  cp -a "$stage" "$web"
  py - "$webgpu_version" "$wheel_tag" "$web/lib" << 'PY'
import io, json, os, sys, urllib.request, zipfile
version, tag, dest = sys.argv[1:]
meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/onnxruntime-ep-webgpu/{version}/json"))
wheel = next(f for f in meta["urls"] if f["filename"].endswith(f"-{tag}.whl"))
data = urllib.request.urlopen(wheel["url"]).read()
copied = 0
with zipfile.ZipFile(io.BytesIO(data)) as zf:
    for name in zf.namelist():
        parts = name.split("/")
        if parts[0] != "onnxruntime_ep_webgpu" or name.endswith("/"):
            continue
        rel = "/".join(parts[1:])
        if rel.endswith((".py", ".md")) or not rel:
            continue
        out = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as handle:
            handle.write(zf.read(name))
        copied += 1
if not copied:
    sys.exit(f"no WebGPU plugin files in {wheel['filename']}")
print(f"WebGPU plugin {version}: {copied} files from {wheel['filename']}")
PY
  zip_stage "$web"
fi
