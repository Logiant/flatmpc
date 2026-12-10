"""Size table of the xmcu_* builds: flash = text + data, static RAM = data + bss (from `size -A`; the linker's
reserved ._user_heap_stack is not counted), worst stack from -fcallgraph-info (stack_depth.py).
Usage (from examples/, after building the xmcu_* envs): python3 scripts/sizes_xmcu.py [path/to/arm-none-eabi-size]
The default size tool is the pinned toolchain package (version 1.140201.0) in PlatformIO's package folder."""
import json, pathlib, re, subprocess, sys
here = pathlib.Path(__file__).parent
build = here.parent / ".pio" / "build"
PIN = "1.140201.0"


def size_tool():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for d in sorted((pathlib.Path.home() / ".platformio" / "packages").glob("toolchain-gccarmnoneeabi*")):
        try:
            if json.loads((d / "package.json").read_text())["version"] == PIN:
                return str(d / "bin" / "arm-none-eabi-size")
        except (OSError, KeyError, ValueError):
            pass
    sys.exit("arm-none-eabi-size of toolchain-gccarmnoneeabi %s not found; pass its path" % PIN)


size = size_tool()
roots = {"ours": "_ZN7flatmpc6Solver10solve_warmERNS_6ResultEid", "tiny": "tiny_solve"}
print("| env | text | data | bss | flash | static RAM | stack main | stack solve |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for b in sorted(build.glob("xmcu_*/firmware.elf")):
    env = b.parent.name
    sec = dict(re.findall(r"^(\.\S+)\s+(\d+)", subprocess.run([size, "-A", str(b)], capture_output=True, text=True).stdout, re.M))
    g = lambda *n: sum(int(sec.get(s, 0)) for s in n)
    text = g(".isr_vector", ".text", ".rodata", ".ARM.extab", ".ARM", ".preinit_array", ".init_array", ".fini_array")
    data, bss = g(".data"), g(".bss")
    st = lambda r: subprocess.run([sys.executable, str(here / "stack_depth.py"), str(b.parent), r],
                                  capture_output=True, text=True).stdout.split(" ")[0]
    solve = next((st(r) for k, r in roots.items() if k in env), "")
    print(f"| {env} | {text} | {data} | {bss} | {text + data} | {data + bss} | {st('main')} | {solve} |")
