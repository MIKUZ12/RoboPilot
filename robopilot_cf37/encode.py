import sys
from .reader import D,reader
from robopilot import preencode as pre
if __name__=='__main__':
 pre.ROOT=D/'cache'
 pre.MAN=D/'manifests'
 pre.task_reader=reader
 pre.run(int(sys.argv[1]),int(sys.argv[2]),False)
