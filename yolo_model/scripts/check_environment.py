"""Report prerequisites without assuming a camera is plugged in."""
import importlib
import json
import platform
import shutil
import subprocess
from pathlib import Path


def main():
    report = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ('torch', 'ultralytics', 'cv2', 'numpy', 'pyzed.sl'):
        try:
            mod = importlib.import_module(name)
            report[name] = {'available': True, 'version': getattr(mod, '__version__', 'SDK binding')}
            if name == 'torch':
                report['cuda_available'] = mod.cuda.is_available()
                report['torch_cuda'] = mod.version.cuda
                if mod.cuda.is_available():
                    report['gpu'] = mod.cuda.get_device_name(0)
                    x = mod.ones((32, 32), device='cuda')
                    report['cuda_compute_ok'] = float((x @ x).sum().item()) == 32768.0
        except Exception as exc:
            report[name] = {'available': False, 'error': str(exc)}
    if shutil.which('nvidia-smi'):
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], capture_output=True, text=True)
        report['nvidia_smi'] = result.stdout.strip() or result.stderr.strip()
    Path('reports').mkdir(exist_ok=True)
    Path('reports/environment.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
