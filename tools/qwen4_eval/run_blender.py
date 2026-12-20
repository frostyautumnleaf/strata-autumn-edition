"""run_blender.py SCRIPT TASK_ID : run the candidate script in empty-scene bpy, then the task's check.  Exit 0 = pass; prints the reason otherwise."""
import sys, io, contextlib, traceback, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from blender_tasks import T
script, tid = sys.argv[1], sys.argv[2]
task = next(t for t in T if t["id"] == tid)
bpy.ops.wm.read_factory_settings(use_empty=True)
src = open(script).read()
try:
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "candidate.py", "exec"), {"__name__": "__main__", "__file__": "candidate.py"})
except SystemExit:
    pass
except BaseException as e:
    print("SCRIPT ERROR:", type(e).__name__, str(e)[:300]); sys.exit(2)
try:
    bpy.context.view_layer.update()
    task["check"](bpy)
except AssertionError as e:
    print("CHECK FAILED:", str(e)[:300]); sys.exit(3)
except BaseException as e:
    print("CHECK ERROR:", type(e).__name__, str(e)[:300]); sys.exit(4)
print("OK")
