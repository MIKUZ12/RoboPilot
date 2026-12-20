"""Live RoboTwin visual policy. Uses Steer-S1's checked Terra backend on the login host."""
from pathlib import Path
import base64, json, os, sys, time
ROOT=Path(__file__).resolve().parent
STEER=Path(os.environ['STEER_S1_ROOT'])
RT=Path(os.environ['RT_INSTALL'])/'RoboTwin'
os.environ.update(ROBOTWIN_PATH=str(RT), GPT_REASONING_EFFORT='medium',
                  GPT_CODEX_AUTH_HOME=str(Path.home()/'.codex'))
sys.path.insert(0,str(STEER/'benchmarks/robotwin'))
from gpt.codex_backend.client import CodexAppServerClient
from gpt.task_recipe import build_task_recipe
MODEL='gpt-6.1-terra'
def obj(**p):
    return dict(type='object',properties=p,required=list(p),additionalProperties=False)
def array(v,n,m=None):
    return dict(type='array',items=v,minItems=n,maxItems=m or n)
def enum(*words):return dict(type='string',enum=list(words))
text=dict(type='string')
num=dict(type='number',minimum=0,maximum=1)
path=dict(anyOf=[array(array(num,2),4,10),dict(type='null')])
box=dict(anyOf=[array(num,4),dict(type='null')])
arm=obj(update=enum('issue','keep','idle'),eef=path,carry=path)
schema=obj(subtask=text,left=arm,right=arm,targets=array(obj(label=text,box=array(num,4)),0,2),
           left_target=dict(type='integer',minimum=-1,maximum=1),right_target=dict(type='integer',minimum=-1,maximum=1))
PROMPT="""You are the real-time visual planner of a simulated RoboPilot V3.7 on the RoboTwin 2.0 benchmark.
Read the latest image(s) and the execution receipt. Respond with the requested JSON guidance only. No tools, filesystem, code or robot actions. Use the updated image at every turn. Give an extremely short, concrete English subtask.
All trajectory points and boxes refer to the whole FRONT head camera image alone. Normalize to [0,1] x right, y down. Each box is tight [xmin,ymin,xmax,ymax] around a visible target object. Give one or two target boxes where visible. Specify each arm's target by 0-based index, -1 if none. Never box robot jaws as an object. Use the target arm in the recipe or instruction, otherwise the same side as the object. Use both arms if needed. For each arm:
- idle when inactive. keep only when its previous plan is unfinished, on track and still valid. On keep/idle both paths must be null. The controller preserves the original plan when you keep.
- issue for a new plan, correction or recovery. eef is an ordered image curve of the gripper fingertip CENTER, starting near the provided current position, through approach and contact. Use 4 to 10 meaningful points per trajectory, not a long series of stationary points. Think in terms of a natural arc. Plans may last more than one 32-action chunk.
- When a target object will be grasped and transported, supply carry as a second ordered curve of the GRASP POINT on the object from grasp to lift and destination (4 to 10 points). Its start must be inside the moving object's box, never the destination. If also showing a landing target, use a separate box. Once already holding the object use carry alone or keep if on course. For pressing, pushing or pure approach only supply eef, carry=null. If grasp is uncertain prioritize the eef approach. If a previous attempt failed, correct it using the latest image. The simulator ends the trial on success, so continue attempting the original instruction.
Read only the task, static recipe, observations, public gripper state and feedback given. The output schema and coordinate convention above take precedence over any legacy output formatting in the recipe."""
class Planner(CodexAppServerClient):
    def __init__(self,folder):
        super().__init__(executable='codex',base_url='',api_key='',run_dir=Path(folder),model=MODEL,
              timeout_s=125,live_image_window=12,visual_replay_images=2,skill_root=ROOT/'planner_context')
    def _launch(self):
        f=self.codex_home/'config.toml'
        s=f.read_text().replace('sandbox_mode = "workspace-write"','sandbox_mode = "read-only"')
        if 'shell_tool' not in s:s+='shell_tool = false\n'
        catalog=Path(os.environ['ZH'])/'private/metadata.json'
        if os.getenv('LOCAL_MODELS')=='1':
            assert catalog.is_file()
            s='model_catalog_json = '+json.dumps(str(catalog))+'\n'+s
        f.write_text(s)
        super()._launch()
    def _developer_instructions(self,task,instruction,workspace,*,task_recipe=''):
        return f'{PROMPT}\nTask {task}\nInstruction {instruction}\nStatic task recipe\n{task_recipe}'
    def query(self,task,instruction,i,rgb,receipt,episode=0,history=None):
        t=time.monotonic()
        from .common import X,read
        recipe=read(X/'protocol/rules.json')[task]
        self.start_episode(episode,task,instruction,recipe)
        url='data:image/jpeg;base64,'+base64.b64encode(rgb).decode()
        content=[dict(type='text',text=json.dumps(dict(chunk=i,task=task,instruction=instruction,
                    receipt=receipt,camera="current head RGB"),separators=(',',':'))),
                 dict(type='image_url',image_url=dict(url=url,detail='high'),camera_name='head',decision=i)]
        answer=self.decide(content,schema,history=history)
        assert answer['model']==MODEL
        plan=json.loads(answer.pop('choices')[0]['message']['content'])
        return dict(guide=plan,meta=dict(**answer,elapsed=time.monotonic()-t,client=self.version,
                                        effort='medium',thread=self.thread_id))
