import sys,subprocess,pathlib
name,cmd=sys.argv[1:]
folder=pathlib.Path('processing_state')
rc=folder/(name+'.exit')
rc.unlink(missing_ok=True)
with open(folder/(name+'.log'),'w') as fp:
 p=subprocess.Popen(['bash','-c','( '+cmd+' ); echo $? > '+str(rc)],stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
print(name,p.pid)
