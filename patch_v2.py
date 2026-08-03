# 1. Copy the ENTIRE patch script from my message two turns back
#    (from "import pathlib, py_compile" down to print("ALL PATCHES DONE"))
pbpaste > patch_v2.py
wc -l patch_v2.py                     # expect ~170 lines
python -c "import ast; ast.parse(open('patch_v2.py').read()); print('syntax ok')"
python patch_v2.py                    # expect ten [ok]/[skip] lines, ALL PATCHES DONE