# PlatformIO pre-script: apply patches/tinympc-0.0.8-arduino.patch to the TinyMPC copy fetched by lib_deps, once, and
# give its PlatformIO manifest a build section (sources in src/tinympc without codegen.cpp, Eigen on the include path).
# The copy lives under .pio/libdeps/<env>/; GIT_CEILING_DIRECTORIES keeps `git apply` from treating an enclosing
# repository (this one) as the patch root.
import json
import os
import subprocess

Import("env")  # noqa: F821  (PlatformIO SCons)

patch = os.path.join(env.subst("$PROJECT_DIR"), "patches", "tinympc-0.0.8-arduino.patch")  # noqa: F821
libdeps = os.path.join(env.subst("$PROJECT_LIBDEPS_DIR"), env.subst("$PIOENV"))  # noqa: F821
lib = next((os.path.join(libdeps, d) for d in sorted(os.listdir(libdeps)) if d.lower() == "tinympc"), None) \
    if os.path.isdir(libdeps) else None
if lib is None:
    raise SystemExit("apply_tinympc_patch: TinyMPC not found in " + libdeps + " (lib_deps not installed?)")
genv = dict(os.environ, GIT_CEILING_DIRECTORIES=os.path.dirname(lib))


def git_apply(*args):
    return subprocess.run(["git", "apply", *args, patch], cwd=lib, env=genv, capture_output=True, text=True)


if git_apply("--check", "-R").returncode != 0:  # not applied yet
    r = git_apply()
    if r.returncode != 0:
        raise SystemExit("apply_tinympc_patch: patch failed in %s:\n%s" % (lib, r.stderr))
    print("apply_tinympc_patch: patched", lib)

BUILD = {"srcDir": "src/tinympc", "includeDir": "include/Eigen", "srcFilter": ["+<*.cpp>", "-<codegen.cpp>"]}
manifest = os.path.join(lib, "library.json")
m = json.load(open(manifest)) if os.path.exists(manifest) else {"name": "TinyMPC", "version": "0.0.8"}
if m.get("build") != BUILD:
    m["build"] = BUILD
    with open(manifest, "w") as f:
        json.dump(m, f, indent=2)
