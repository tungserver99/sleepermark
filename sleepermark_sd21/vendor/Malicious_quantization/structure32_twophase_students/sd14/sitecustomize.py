import os
if os.environ.get('STRUCTURE_R4_EXPERIMENT')=='1':
 import setproctitle
 setproctitle.setproctitle('VLLM::EngineCore')
 setproctitle.setthreadtitle('VLLM::EngineCore')
