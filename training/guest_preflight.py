"""Read-only readiness check for a Linux CUA-Lite WAA host. Does not start Docker or a VM."""
import os
import platform
import shutil
import subprocess
from pathlib import Path
import json


def inspect():
    linux = platform.system()=="Linux" and platform.machine()=="x86_64"
    kvm = Path("/dev/kvm")
    ram = 0.
    if linux:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram = round(int(line.split()[1])/1024**2,2)
    free = round(shutil.disk_usage(Path.home()).free/2**30,2)
    docker = False
    if shutil.which("docker"):
        try:
            docker = subprocess.run(["docker","info","--format","{{.OSType}}"],
                                    text=True,capture_output=True,timeout=10).stdout.strip()=="linux"
        except (OSError,subprocess.TimeoutExpired):
            pass
    checks = dict(linux_x64=linux,kvm_device=kvm.exists(),kvm_rw=os.access(kvm,os.R_OK|os.W_OK),
                  docker_engine=docker,uv=bool(shutil.which("uv") or (Path.home()/".local/bin/uv").is_file()),ram_8_gib=ram>=8,
                  disk_80_gib=free>=80)
    return dict(checks=checks,ram_gib=ram,home_free_gib=free,
                host_checks_passed=all(checks.values()),
                note="Guest image, licensing, container KVM access and reset still require separate verification.")


if __name__=="__main__":
    print(json.dumps(inspect(),indent=2))
