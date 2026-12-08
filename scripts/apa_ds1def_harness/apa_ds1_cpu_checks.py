"""Run device-free validation and the unchanged AB-1 CPU harness suite.

Prior art: pytest (Krekel et al.), AB-1 tests (2026), AST syntax checks. Taken:
existing tests on the byte-identical exported corpus; ours: DS1 receipt paths.
No new algorithm. Historical source-freeze tests do not apply to a new ABI.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

def main():
    from apa_ds1_host import main as host
    host()

if __name__=='__main__':main()
