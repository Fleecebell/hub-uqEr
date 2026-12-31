"""在系统分配的临时端口运行离线服务。不会读取凭据、请求外网或停止已有服务。"""
from pathlib import Path
import os, subprocess, sys, threading

src=Path(__file__).resolve().parent
if '--offline' not in sys.argv:sys.argv.append('--offline')
import server

names=[s for s in sys.argv[1:] if s in ('test','verify','study-test','perf')]
if not names:names=['test','verify','study-test']
assert server.KEY==''
with server.ThreadingHTTPServer((server.HOST,0),server.Handler) as http:
    server.PORT=http.server_port
    server.HOME=f'http://{server.HOST}:{server.PORT}'
    thread=threading.Thread(target=http.serve_forever,daemon=True)
    thread.start()
    try:
        env=dict(os.environ,DEVBASE_TEST_URL=server.HOME+'/')
        for name in names:
            subprocess.run(['node',str(src/(name+'.cjs'))],cwd=src.parent,check=True,env=env)
    finally:
        http.shutdown()
        thread.join()

