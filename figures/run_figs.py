"""run figure programs one after the other and print their messages"""

import runpy, sys, time, os, logging

logging.getLogger("fontTools").setLevel(logging.ERROR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run(*names):
    for f in names:
        for m in ("style", "common", "theory", "curves", "birkhoff", "manifolds"):
            sys.modules.pop(m, None)
        print("=====", f)
        t = time.time()
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), f + ".py"), run_name="__main__")
        print("%.1f s" % (time.time() - t), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
