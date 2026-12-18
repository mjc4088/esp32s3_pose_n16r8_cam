"""Run from this workspace with ebg Python and MinGW. Does not change the selected model."""
import subprocess
import sys
from select_model import ROOT, prepare, tempfile, shutil
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(4)
project=next(ROOT.parent.glob("*/verify_esp32_export.py")).parent
sys.path.insert(0,str(project))
import verify_esp32_export as original
import predict

for hdr in sorted(project.glob("*/*/*_esp32/layers.h")):
    arch=hdr.parent.parent.name
    if len(sys.argv)>1 and arch not in sys.argv[1:]:
        continue
    pth=hdr.parent.with_name(hdr.parent.name[:-6]+".pth")
    model,_=original.build_torch_model(pth)
    with tempfile.TemporaryDirectory(dir=ROOT) as name:
        w=ROOT/name
        for f in ["pose.h","pose.cpp","conv_worker.h"]:
            shutil.copyfile(ROOT/"src"/f,w/f)
        has_flash=prepare(hdr,w)
        shutil.copyfile(w/"src"/"selected.h",w/"selected.h")
        shutil.copyfile(hdr.parent/"MODEL.BIN",w/"model.bin")
        shutil.copyfile(ROOT/"tools"/"check.cpp",w/"check.cpp")
        args=["g++","-std=c++17","-O3","-pthread","pose.cpp","check.cpp","-o","test.exe"]
        if not has_flash:
            args.insert(1,"-DPOSE_HOST_SERIAL")
        subprocess.run(args,cwd=w,check=True)
        cmd=[str(w/"test.exe"),"input.rgb","model.bin","scores.bin"]
        for sample in [ROOT/"sample.rgb",project/"tf_samples"/"Y0P5.RGB"]:
            shutil.copyfile(sample,w/"input.rgb")
            subprocess.run(cmd,cwd=w,check=True)
            rgb=np.fromfile(sample,dtype=np.uint8).reshape(224,224,3)
            with torch.inference_mode():
                expected=torch.cat(model(predict.preprocess(Image.fromarray(rgb)).unsqueeze(0)),dim=1).numpy().reshape(2,360)
            actual=np.fromfile(w/"scores.bin",dtype="<f4").reshape(2,360)
            delta=np.max(np.abs(actual-expected))
            print("max abs error",delta,flush=True)
            assert delta<0.01 and (actual.argmax(1)==expected.argmax(1)).all()
        with open(w/"model.bin","r+b") as f:
            f.seek(-1,2)
            val=f.read(1)[0]
            f.seek(-1,2)
            f.write(bytes([val^1]))
        assert subprocess.run(cmd,cwd=w,capture_output=True).returncode in (4,5)
        import time
        time.sleep(.3)
    print("PASS",arch,flush=True)

