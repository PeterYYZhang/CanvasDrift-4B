"""Runtime stage timing, JSONL iteration diagnostics and disagreement previews."""
from contextlib import contextmanager
import json,time
from pathlib import Path
import torch
from PIL import Image
from canvasdrift_common.io import json_safe

@contextmanager
def timed(log,stage,device,**labels):
    if device.type=='cuda':torch.cuda.synchronize(device)
    start=time.perf_counter()
    yield
    if device.type=='cuda':torch.cuda.synchronize(device)
    log.setdefault('timings',[]).append({'stage':stage,'seconds':time.perf_counter()-start,**labels})

class Artifacts:
    def __init__(self,cfg,prefix):
        self.cfg=cfg;self.root=Path(cfg.logging.out_dir);self.root.mkdir(parents=True,exist_ok=True)
        self.prefix=prefix;self.path=self.root/(prefix+'_iterations.jsonl')
        if cfg.logging.json_every_iter:self.path.write_text('')
    def iteration(self,row):
        if self.cfg.logging.json_every_iter:
            with self.path.open('a') as file:file.write(json.dumps(json_safe(row),allow_nan=False)+'\n')
    def mu(self,mu,step):
        array=(mu.detach().float().cpu().clamp(0,1)*255).round().byte().numpy()
        path=self.root/f'{self.prefix}_mu_hr{step+1}.png'
        Image.fromarray(array).save(path)
        return str(path)
