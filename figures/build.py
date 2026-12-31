"""Compile a C file of this folder into a shared library; the name of the library contains a check sum of the source."""

import os, subprocess, hashlib, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def library(name):
    src = os.path.join(HERE, name + ".c")
    tag = hashlib.md5(open(src, "rb").read()).hexdigest()[:10]
    d = os.path.join(HERE, ".cache")
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, "lib%s_%s.so" % (name, tag))
    if not os.path.exists(lib):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", lib, src, "-lm"], check=True
        )
    return lib
