from pathlib import Path
import os,sys
from stage import DE,DT
os.environ.update(GPT_REASONING_EFFORT='medium',GPT_CODEX_AUTH_HOME=str(Path.home()/'.codex'))
sys.path.insert(0,str(DT))
from gpt.codex_backend.client import CodexAppServerClient
MODEL='gpt-6.1-terra'
class Critic(CodexAppServerClient):
    def __init__(self,folder):
        super().__init__(executable='codex',base_url='',api_key='',run_dir=Path(folder),model=MODEL,
             timeout_s=140,live_image_window=12,visual_replay_images=2,skill_root=DE/'review_contract')
    def _launch(self):
        f=self.codex_home/'config.toml'
        s=f.read_text().replace('sandbox_mode = "workspace-write"','sandbox_mode = "read-only"')
        if 'shell_tool' not in s:s+='shell_tool = false\n'
        f.write_text(s)
        super()._launch()
