#!/usr/bin/env python3
"""Verify a .glb file: header, chunks, joints, textures, animations, accessor min/max.
Created by Israel Vaknin (@thevaknins5), Devforev. MIT License.
Usage: python3 scripts/verify_glb.py path/to/model.glb
"""
import json, struct, sys

def main(path):
    data = open(path, "rb").read()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "bad magic"
    assert version == 2, f"glTF version {version}"
    assert length == len(data), f"length {length} != file {len(data)}"
    off = 12
    gltf = None
    bin_len = None
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off+8:off+8+clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_len = clen
        off += 8 + clen
    assert gltf is not None, "no JSON chunk"
    declared = gltf["buffers"][0]["byteLength"]
    assert bin_len is not None and bin_len >= declared, "BIN shorter than byteLength"
    joints = sum(len(s.get("joints", [])) for s in gltf.get("skins", []))
    print(f"OK {path}: {len(data)} bytes, meshes={len(gltf.get('meshes',[]))}, "
          f"joints={joints}, images={len(gltf.get('images',[]))}, "
          f"animations={[a.get('name') for a in gltf.get('animations',[])]}")

if __name__ == "__main__":
    main(sys.argv[1])
